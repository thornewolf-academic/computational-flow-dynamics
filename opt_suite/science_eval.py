"""General-grid fast PFI solver (DST-Thomas FP64/FP32, Jacobi) for error audits, archive comparison, and JFM 2013 replication."""

from __future__ import annotations

import ctypes
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_LIBOMP_DIRS = ("/opt/homebrew/opt/libomp/lib", "/usr/local/opt/libomp/lib")


def bootstrap_omp(threads: int = 6) -> None:
    if sys.platform == "darwin" and os.environ.get("_SCIENCE_OMP_READY") != "1":
        for d in _LIBOMP_DIRS:
            if (Path(d) / "libomp.dylib").exists():
                env = os.environ.copy()
                cur = env.get("DYLD_LIBRARY_PATH", "")
                if d not in cur.split(":"):
                    env["DYLD_LIBRARY_PATH"] = f"{d}:{cur}" if cur else d
                root_dir = str(Path(__file__).resolve().parents[1])
                cur_pp = env.get("PYTHONPATH", "")
                if root_dir not in cur_pp.split(":"):
                    env["PYTHONPATH"] = f"{root_dir}:{cur_pp}" if cur_pp else root_dir
                env["NUMBA_THREADING_LAYER"] = "omp"
                env["OMP_WAIT_POLICY"] = "ACTIVE"
                env["NUMBA_NUM_THREADS"] = str(threads)
                env["_SCIENCE_OMP_READY"] = "1"
                os.execve(sys.executable, [sys.executable, *sys.argv], env)


from opt_suite.python_num.fftw_bridge import (  # noqa: E402
    CFUNC_EXEC32,
    CFUNC_EXEC64,
    get_fftw_plan,
)
from PythonCFC.pfi_solver import FlowState, SimulationConfig, initial_state, make_grid  # noqa: E402


def _build_kernels():
    import numba
    from numba import njit, prange

    @njit(fastmath=True, boundscheck=False, nogil=True, parallel=True, error_model="numpy")
    def step_omega(omega, old_omega, u, v, dm, inv_dm2, cx2, cy2, alpha, alpha_x, alpha_y):
        nx = omega.shape[0] - 2
        my = omega.shape[1] - 2
        for i in prange(1, nx + 1):
            for j in range(1, my + 1):
                idm2 = inv_dm2[i, j]
                omega[i, j] = (
                    old_omega[i, j] * (1.0 - alpha * idm2)
                    + (
                        old_omega[i + 1, j] * (-cx2 * u[i + 1, j] * dm[i + 1, j] + alpha_x)
                        + old_omega[i - 1, j] * (cx2 * u[i - 1, j] * dm[i - 1, j] + alpha_x)
                        + old_omega[i, j + 1] * (-cy2 * v[i, j + 1] * dm[i, j + 1] + alpha_y)
                        + old_omega[i, j - 1] * (cy2 * v[i, j - 1] * dm[i, j - 1] + alpha_y)
                    )
                    * idm2
                )

    @njit(fastmath=True, boundscheck=False, nogil=True, parallel=True, error_model="numpy")
    def apply_boundaries_nojet(
        omega, psi, u, v, x, y, dm, inv_dm, inv_dm2, dx2, dy2, dyy, circulation, boundary_layers
    ):
        nx = omega.shape[0] - 2
        my = omega.shape[1] - 2
        inv_2dyy = 1.0 / (2.0 * dyy)
        inv_dy2 = 1.0 / dy2
        inv_dx2 = 1.0 / dx2
        y_top_m1 = y[my + 1] - 1.0

        # Lower & Upper walls
        for p in range(nx + 2):
            psi[p, 0] = 0.0
            omega[p, 0] = (-8.0 * psi[p, 1] + psi[p, 2]) * inv_2dyy * inv_dm2[p, 0]
            u[p, 0] = 0.0
            v[p, 0] = 0.0

            xp_c = x[p] + circulation
            omega[p, my + 1] = 0.0
            psi[p, my + 1] = xp_c * y_top_m1
            u[p, my + 1] = xp_c * inv_dm[p, my + 1]
            v[p, my + 1] = -y_top_m1 * inv_dm[p, my + 1]

        # Side walls
        x0_c = x[0] + circulation
        xn_c = x[nx + 1] + circulation
        for j in range(1, my + 1):
            if j + 1 <= boundary_layers:
                omega[0, j] = omega[1, j]
                psi[0, j] = psi[1, j]
                u[0, j] = u[1, j]
                v[0, j] = v[1, j]
                omega[nx + 1, j] = omega[nx, j]
                psi[nx + 1, j] = psi[nx, j]
                u[nx + 1, j] = u[nx, j]
                v[nx + 1, j] = v[nx, j]
            else:
                ym1 = y[j] - 1.0
                omega[0, j] = 0.0
                psi[0, j] = x0_c * ym1
                u[0, j] = x0_c * inv_dm[0, j]
                v[0, j] = -ym1 * inv_dm[0, j]
                omega[nx + 1, j] = 0.0
                psi[nx + 1, j] = xn_c * ym1
                u[nx + 1, j] = xn_c * inv_dm[nx + 1, j]
                v[nx + 1, j] = -ym1 * inv_dm[nx + 1, j]

        # Interior velocities
        for i in prange(1, nx + 1):
            for j in range(1, my + 1):
                idm = inv_dm[i, j]
                u[i, j] = (psi[i, j + 1] - psi[i, j - 1]) * inv_dy2 * idm
                v[i, j] = -(psi[i + 1, j] - psi[i - 1, j]) * inv_dx2 * idm

    @njit(fastmath=True, boundscheck=False, nogil=True, parallel=True, error_model="numpy")
    def build_rhs_dst64(buf, omega, psi, dm2, dxx, kappa2):
        nx = buf.shape[0]
        my = buf.shape[1]
        for i in prange(nx):
            ii = i + 1
            for j in range(my):
                jj = j + 1
                buf[i, j] = -dxx * omega[ii, jj] * dm2[ii, jj]
        for j in range(my):
            buf[0, j] -= psi[0, j + 1]
            buf[nx - 1, j] -= psi[nx + 1, j + 1]
        for i in range(nx):
            buf[i, 0] -= kappa2 * psi[i + 1, 0]
            buf[i, my - 1] -= kappa2 * psi[i + 1, my + 1]

    @njit(fastmath=True, boundscheck=False, nogil=True, parallel=True, error_model="numpy")
    def thomas_x_fp64(buf, inv_d, mult, scale):
        nx = buf.shape[0]
        my = buf.shape[1]
        # Tile across my for parallel SIMD along contiguous j
        n_tiles = 12
        tile = (my + n_tiles - 1) // n_tiles
        for t in prange(n_tiles):
            j0 = t * tile
            j1 = j0 + tile
            if j1 > my:
                j1 = my
            if j0 >= j1:
                continue
            for i in range(1, nx):
                for j in range(j0, j1):
                    buf[i, j] -= mult[i, j] * buf[i - 1, j]
            for j in range(j0, j1):
                buf[nx - 1, j] *= inv_d[nx - 1, j]
            for i in range(nx - 2, -1, -1):
                for j in range(j0, j1):
                    buf[i, j] = (buf[i, j] - buf[i + 1, j]) * inv_d[i, j]
            for i in range(nx):
                for j in range(j0, j1):
                    buf[i, j] *= scale

    @njit(fastmath=True, boundscheck=False, nogil=True, parallel=True, error_model="numpy")
    def build_res_fp32(buf32, omega, psi, dm2, dxx, kappa2):
        nx = buf32.shape[0]
        my = buf32.shape[1]
        diag = 2.0 * (1.0 + kappa2)
        for i in prange(nx):
            ii = i + 1
            for j in range(my):
                jj = j + 1
                r = (
                    dxx * omega[ii, jj] * dm2[ii, jj]
                    + psi[ii + 1, jj]
                    + psi[ii - 1, jj]
                    + kappa2 * (psi[ii, jj + 1] + psi[ii, jj - 1])
                    - diag * psi[ii, jj]
                )
                buf32[i, j] = np.float32(-r)

    @njit(fastmath=True, boundscheck=False, nogil=True, parallel=True, error_model="numpy")
    def thomas_x_fp32(buf32, inv_d32, mult32, scale32):
        nx = buf32.shape[0]
        my = buf32.shape[1]
        n_tiles = 12
        tile = (my + n_tiles - 1) // n_tiles
        for t in prange(n_tiles):
            j0 = t * tile
            j1 = j0 + tile
            if j1 > my:
                j1 = my
            if j0 >= j1:
                continue
            for i in range(1, nx):
                for j in range(j0, j1):
                    buf32[i, j] -= mult32[i, j] * buf32[i - 1, j]
            for j in range(j0, j1):
                buf32[nx - 1, j] *= inv_d32[nx - 1, j]
            for i in range(nx - 2, -1, -1):
                for j in range(j0, j1):
                    buf32[i, j] = (buf32[i, j] - buf32[i + 1, j]) * inv_d32[i, j]
            for i in range(nx):
                for j in range(j0, j1):
                    buf32[i, j] *= scale32

    @njit(fastmath=True, boundscheck=False, nogil=True, parallel=True, error_model="numpy")
    def copy_interior_from_buf64(psi, buf):
        nx = buf.shape[0]
        my = buf.shape[1]
        for i in prange(nx):
            for j in range(my):
                psi[i + 1, j + 1] = buf[i, j]

    @njit(fastmath=True, boundscheck=False, nogil=True, parallel=True, error_model="numpy")
    def add_interior_from_buf32(psi, buf32):
        nx = buf32.shape[0]
        my = buf32.shape[1]
        for i in prange(nx):
            for j in range(my):
                psi[i + 1, j + 1] += np.float64(buf32[i, j])

    @njit(fastmath=True, boundscheck=False, nogil=True, parallel=True, error_model="numpy")
    def extrapolate_interior(psi, psi_prev):
        nx = psi.shape[0] - 2
        my = psi.shape[1] - 2
        for i in prange(1, nx + 1):
            for j in range(1, my + 1):
                cur = psi[i, j]
                psi[i, j] = 2.0 * cur - psi_prev[i, j]
                psi_prev[i, j] = cur

    @njit(fastmath=True, boundscheck=False, nogil=True, parallel=True, error_model="numpy")
    def jacobi_solve(psi, psi_b, rhs, omega, dm2, kappa_a, kappa2, dxx, tol, max_iters):
        nx = psi.shape[0] - 2
        my = psi.shape[1] - 2
        c_x = kappa_a
        c_y = kappa_a * kappa2
        c_rhs = kappa_a * dxx
        for i in prange(1, nx + 1):
            for j in range(1, my + 1):
                rhs[i, j] = c_rhs * omega[i, j] * dm2[i, j]
        # Sync boundary strips into psi_b
        for i in range(nx + 2):
            psi_b[i, 0] = psi[i, 0]
            psi_b[i, my + 1] = psi[i, my + 1]
        for j in range(1, my + 1):
            psi_b[0, j] = psi[0, j]
            psi_b[nx + 1, j] = psi[nx + 1, j]

        src = psi
        dst = psi_b
        count = 0
        exceeded = 1
        while exceeded > 0 and count < max_iters:
            exceeded = 0
            for i in prange(1, nx + 1):
                rex = 0
                for j in range(1, my + 1):
                    val = (
                        rhs[i, j]
                        + c_x * (src[i + 1, j] + src[i - 1, j])
                        + c_y * (src[i, j + 1] + src[i, j - 1])
                    )
                    dst[i, j] = val
                    if abs(val - src[i, j]) > tol:
                        rex += 1
                exceeded += rex
            src, dst = dst, src
            count += 1
        if count % 2 == 1:
            for i in prange(1, nx + 1):
                for j in range(1, my + 1):
                    psi[i, j] = src[i, j]
        return count

    @njit(fastmath=True, boundscheck=False, nogil=True, parallel=True, error_model="numpy")
    def max_abs_diff(a, b):
        nx2 = a.shape[0]
        my2 = a.shape[1]
        row_max = np.zeros(nx2, dtype=np.float64)
        for i in prange(nx2):
            m = 0.0
            for j in range(my2):
                d = abs(a[i, j] - b[i, j])
                if d > m:
                    m = d
            row_max[i] = m
        out = 0.0
        for i in range(nx2):
            if row_max[i] > out:
                out = row_max[i]
        return out

    @njit(fastmath=True, boundscheck=False, nogil=True, parallel=True, error_model="numpy")
    def poisson_res_inf(omega, psi, dm2, dxx, kappa2):
        nx = omega.shape[0] - 2
        my = omega.shape[1] - 2
        diag = 2.0 * (1.0 + kappa2)
        row_max = np.zeros(nx, dtype=np.float64)
        for i in prange(1, nx + 1):
            m = 0.0
            for j in range(1, my + 1):
                r = abs(
                    dxx * omega[i, j] * dm2[i, j]
                    + psi[i + 1, j]
                    + psi[i - 1, j]
                    + kappa2 * (psi[i, j + 1] + psi[i, j - 1])
                    - diag * psi[i, j]
                )
                if r > m:
                    m = r
            row_max[i - 1] = m
        out = 0.0
        for i in range(nx):
            if row_max[i] > out:
                out = row_max[i]
        return out

    @njit(fastmath=True, boundscheck=False, nogil=True, error_model="numpy")
    def run_dst_thomas_driver(
        omega,
        psi,
        u,
        v,
        x,
        y,
        dm,
        dm2,
        inv_dm,
        inv_dm2,
        dx2,
        dy2,
        dxx,
        dyy,
        kappa2,
        cx2,
        cy2,
        alpha,
        alpha_x,
        alpha_y,
        circulation,
        boundary_layers,
        steps,
        plan_ptr,
        buf64,
        buf32,
        inv_d64,
        mult64,
        inv_d32,
        mult32,
        scale64,
        scale32,
        use_fp32,
        use_extrap,
        probe_i,
        probe_j,
        probe_out,
        check_stride,
        steady_tol,
    ):
        nx2, my2 = omega.shape[0], omega.shape[1]
        old_omega = np.empty_like(omega)
        psi_prev = psi.copy()
        buf_addr = buf32.ctypes.data if use_fp32 else buf64.ctypes.data
        last_omtol = 1.0
        last_psitol = 1.0
        completed = 0
        for step in range(1, steps + 1):
            old_omega[:, :] = omega
            if check_stride > 0 and (step % check_stride == 0 or step == steps):
                psi_snap = psi.copy()
            step_omega(omega, old_omega, u, v, dm, inv_dm2, cx2, cy2, alpha, alpha_x, alpha_y)
            if use_extrap and step >= 2:
                extrapolate_interior(psi, psi_prev)
            elif use_extrap and step == 1:
                psi_prev[:, :] = psi
            if use_fp32:
                build_res_fp32(buf32, omega, psi, dm2, dxx, kappa2)
                CFUNC_EXEC32(plan_ptr, buf_addr, buf_addr)
                thomas_x_fp32(buf32, inv_d32, mult32, scale32)
                CFUNC_EXEC32(plan_ptr, buf_addr, buf_addr)
                add_interior_from_buf32(psi, buf32)
            else:
                build_rhs_dst64(buf64, omega, psi, dm2, dxx, kappa2)
                CFUNC_EXEC64(plan_ptr, buf_addr, buf_addr)
                thomas_x_fp64(buf64, inv_d64, mult64, scale64)
                CFUNC_EXEC64(plan_ptr, buf_addr, buf_addr)
                copy_interior_from_buf64(psi, buf64)
            apply_boundaries_nojet(
                omega, psi, u, v, x, y, dm, inv_dm, inv_dm2, dx2, dy2, dyy, circulation, boundary_layers
            )
            completed = step
            if probe_i >= 0 and step - 1 < probe_out.shape[0]:
                probe_out[step - 1] = u[probe_i, probe_j]
            if check_stride > 0 and (step % check_stride == 0 or step == steps):
                last_omtol = max_abs_diff(omega, old_omega)
                last_psitol = max_abs_diff(psi, psi_snap)
                if steady_tol > 0.0 and last_omtol < steady_tol and last_psitol < steady_tol:
                    break
        return completed, last_omtol, last_psitol

    @njit(fastmath=True, boundscheck=False, nogil=True, error_model="numpy")
    def run_jacobi_driver(
        omega,
        psi,
        u,
        v,
        x,
        y,
        dm,
        dm2,
        inv_dm,
        inv_dm2,
        dx2,
        dy2,
        dxx,
        dyy,
        kappa2,
        kappa_a,
        cx2,
        cy2,
        alpha,
        alpha_x,
        alpha_y,
        circulation,
        boundary_layers,
        tol,
        steps,
        check_stride,
        steady_tol,
    ):
        old_omega = np.empty_like(omega)
        psi_b = np.empty_like(psi)
        rhs = np.empty_like(psi)
        total_iters = 0
        last_omtol = 1.0
        last_psitol = 1.0
        completed = 0
        for step in range(1, steps + 1):
            old_omega[:, :] = omega
            if check_stride > 0 and (step % check_stride == 0 or step == steps):
                psi_snap = psi.copy()
            step_omega(omega, old_omega, u, v, dm, inv_dm2, cx2, cy2, alpha, alpha_x, alpha_y)
            total_iters += jacobi_solve(
                psi, psi_b, rhs, omega, dm2, kappa_a, kappa2, dxx, tol, 200000
            )
            apply_boundaries_nojet(
                omega, psi, u, v, x, y, dm, inv_dm, inv_dm2, dx2, dy2, dyy, circulation, boundary_layers
            )
            completed = step
            if check_stride > 0 and (step % check_stride == 0 or step == steps):
                last_omtol = max_abs_diff(omega, old_omega)
                last_psitol = max_abs_diff(psi, psi_snap)
                if steady_tol > 0.0 and last_omtol < steady_tol and last_psitol < steady_tol:
                    break
        return completed, total_iters, last_omtol, last_psitol

    return run_dst_thomas_driver, run_jacobi_driver, poisson_res_inf


_KERNELS = None
_THOMAS_CACHE: dict[tuple[int, int, float], tuple[Any, ...]] = {}


def _get_thomas_factors(nx: int, my: int, kappa2: float):
    key = (nx, my, kappa2)
    if key in _THOMAS_CACHE:
        return _THOMAS_CACHE[key]
    ky = np.arange(1, my + 1, dtype=np.float64)
    # Use exact -4*sin^2 to avoid 1-cos catastrophic cancellation!
    lam_y = -4.0 * np.sin(0.5 * np.pi * ky / (my + 1)) ** 2
    diag0 = -2.0 + kappa2 * lam_y  # shape (my,)
    inv_d64 = np.empty((nx, my), dtype=np.float64)
    mult64 = np.zeros((nx, my), dtype=np.float64)
    inv_d64[0, :] = 1.0 / diag0
    for i in range(1, nx):
        m = inv_d64[i - 1, :]
        mult64[i, :] = m
        inv_d64[i, :] = 1.0 / (diag0 - m)
    inv_d32 = inv_d64.astype(np.float32)
    mult32 = mult64.astype(np.float32)
    scale64 = 1.0 / (2.0 * (my + 1))
    scale32 = np.float32(scale64)
    val = (inv_d64, mult64, inv_d32, mult32, scale64, scale32)
    _THOMAS_CACHE[key] = val
    return val


def run_fast_science(
    config: SimulationConfig,
    steps: int,
    state: FlowState | None = None,
    *,
    method: str = "dst_thomas_fp64",
    probe_ij: tuple[int, int] | None = None,
    check_stride: int = 500,
    steady_tol: float = 0.0,
    fftw_threads: int = 4,
) -> dict[str, Any]:
    global _KERNELS
    if _KERNELS is None:
        _KERNELS = _build_kernels()
    run_dst_driver, run_jac_driver, res_fn = _KERNELS

    grid = make_grid(config)
    st = initial_state(config) if state is None else state.copy()
    inv_dm = 1.0 / grid.dm
    inv_dm2 = 1.0 / grid.dm2
    nx, my = config.nx, config.my

    probe_i, probe_j = probe_ij if probe_ij is not None else (-1, -1)
    probe_out = np.empty(steps if probe_i >= 0 else 1, dtype=np.float64)

    t0 = time.perf_counter()
    if method.startswith("dst_thomas"):
        inv_d64, mult64, inv_d32, mult32, scale64, scale32 = _get_thomas_factors(nx, my, grid.kappa2)
        use_fp32 = "fp32" in method
        use_extrap = "e1" in method
        buf64 = np.empty((nx, my), dtype=np.float64)
        buf32 = np.empty((nx, my), dtype=np.float32)
        plan = get_fftw_plan(
            "dst1d_axis1", nx, my, precision="float32" if use_fp32 else "float64", nthreads=fftw_threads
        )
        plan_ptr = plan.plan_ptr
        completed, omtol, psitol = run_dst_driver(
            st.omega,
            st.psi,
            st.u,
            st.v,
            grid.x,
            grid.y,
            grid.dm,
            grid.dm2,
            inv_dm,
            inv_dm2,
            grid.dx2,
            grid.dy2,
            grid.dxx,
            grid.dyy,
            grid.kappa2,
            grid.cx2,
            grid.cy2,
            grid.alpha,
            grid.alpha_x,
            grid.alpha_y,
            config.circulation,
            config.boundary_layers,
            steps,
            plan_ptr,
            buf64,
            buf32,
            inv_d64,
            mult64,
            inv_d32,
            mult32,
            scale64,
            scale32,
            use_fp32,
            use_extrap,
            probe_i,
            probe_j,
            probe_out,
            check_stride,
            steady_tol,
        )
        total_iters = completed
    elif method == "jacobi":
        completed, total_iters, omtol, psitol = run_jac_driver(
            st.omega,
            st.psi,
            st.u,
            st.v,
            grid.x,
            grid.y,
            grid.dm,
            grid.dm2,
            inv_dm,
            inv_dm2,
            grid.dx2,
            grid.dy2,
            grid.dxx,
            grid.dyy,
            grid.kappa2,
            grid.kappa_a,
            grid.cx2,
            grid.cy2,
            grid.alpha,
            grid.alpha_x,
            grid.alpha_y,
            config.circulation,
            config.boundary_layers,
            config.tolerance,
            steps,
            check_stride,
            steady_tol,
        )
    else:
        raise ValueError(f"Unknown method: {method}")
    elapsed = time.perf_counter() - t0
    res = float(res_fn(st.omega, st.psi, grid.dm2, grid.dxx, grid.kappa2))
    return {
        "state": st,
        "completed_steps": int(completed),
        "total_psi_iters": int(total_iters),
        "omtol": float(omtol),
        "psitol": float(psitol),
        "poisson_res": res,
        "elapsed_seconds": elapsed,
        "probe": probe_out[:completed] if probe_i >= 0 else None,
    }

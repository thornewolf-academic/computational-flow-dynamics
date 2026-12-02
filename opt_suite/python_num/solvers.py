"""Phase 2 Python Numerical Optimization Suite — 6 Poisson Solvers x 3 Binary Factors (48 configs).

Implements the full 6 x 2 x 2 x 2 orthogonal numerical factorial design:
- Factor `solver`:
    1. `jacobi`     : Converged Jacobi (max|psi_new - psi_old| <= tol), OpenMP + NEON baseline
    2. `rbsor`      : Red-Black SOR with exact optimal omega_opt, true residual checked every 8 sweeps
    3. `linesor`    : 4-way interleaved parallel Red-Black Y-Line SOR with precomputed Thomas LU &
                      exact optimal omega_line, true residual checked every 4 sweeps
    4. `mg`         : Geometric Multigrid V(1,1)-cycle with full coarsening & 4-way Y-Line RB smoother
                      (parallel on fine levels, zero-barrier serial on coarse levels), true residual
                      checked per V-cycle
    5. `dst_thomas` : Hockney Fourier-Tridiagonal Direct Solver (batched 1D DST-I along contiguous y via
                      FFTW3 inside @njit + L1-tiled parallel unit-stride SIMD Thomas along x)
    6. `dst2d`      : 2D Spectral Fast Poisson Direct Solver (2D DST-I via FFTW3 inside @njit)
- Factor `N1_extrap` (`extrap` in {0, 1}):
    Temporal warm-start extrapolation `psi_guess = 2*psi - psi_prev` for timestep >= 2 (exact BCs preserved).
- Factor `N2_mixed_fp32` (`mixed` in {0, 1}):
    Delta-formulation mixed-precision FP32/FP64 refinement: exact FP64 residual `r = dxx*omega*dm2 + L(psi_guess)`,
    solve `L(delta_psi) = -r` with homogeneous zero BCs in FP32, accumulate `psi += float64(delta_psi)`.
- Factor `N3_flux_fuse` (`flux` in {0, 1}):
    Scaled flux formulation `uhat = u*dm`, `vhat = v*dm` inside the timestep loop (preserving exact side-BC
    dm ratios and ordered wall jet vorticity correction), reconstructing physical `u, v` once at the end.

All winning Phase 1 optimizations (LLVM fastmath/boundscheck=False/nogil, OpenMP active-wait threading,
precomputed reciprocals and jet primitives, zero-copy ping-pong for omega & psi, NEON-vectorized
boolean convergence checks, and zero-overhead in-kernel FFTW3 execution via ctypes CFUNCTYPE) are
baked into per-solver whole-simulation @njit drivers.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numba import njit, prange

from PythonCFC.pfi_solver import FORTRAN_PI, FlowState, SimulationConfig, initial_state, make_grid

from .fftw_bridge import (
    CFUNC_EXEC32,
    CFUNC_EXEC64,
    FFTWPlanHandle,
    default_fftw_threads,
    execute_dst_inplace,
    get_fftw_plan,
)

SolverName = Literal["jacobi", "rbsor", "linesor", "mg", "dst_thomas", "dst2d"]
SOLVERS: tuple[SolverName, ...] = ("jacobi", "rbsor", "linesor", "mg", "dst_thomas", "dst2d")

# Enable Numba OpenMP parallel loops when low-latency OpenMP active-wait is active;
# otherwise fall back to single-core NEON (avoids macOS workqueue ~80 us barrier drag).
USE_PARALLEL = os.environ.get("NUMBA_THREADING_LAYER", "").lower() in ("omp", "tbb")

_NJIT_SER = dict(fastmath=True, boundscheck=False, nogil=True, error_model="numpy")
_NJIT_PAR = dict(fastmath=True, boundscheck=False, nogil=True, error_model="numpy", parallel=USE_PARALLEL)


# =============================================================================
# Core shared @njit primitives (omega, boundaries, extrapolation, residuals)
# =============================================================================


@njit(**_NJIT_PAR)
def _omega_step_std(
    omega_out,
    omega_in,
    u,
    v,
    dm,
    c_center,
    inv_dm2,
    cx2,
    cy2,
    alpha_x,
    alpha_y,
    nx,
    my,
):
    for i in prange(1, nx + 1):
        for j in range(1, my + 1):
            omega_out[i, j] = (
                omega_in[i, j] * c_center[i, j]
                + (
                    omega_in[i + 1, j] * (-cx2 * u[i + 1, j] * dm[i + 1, j] + alpha_x)
                    + omega_in[i - 1, j] * (cx2 * u[i - 1, j] * dm[i - 1, j] + alpha_x)
                    + omega_in[i, j + 1] * (-cy2 * v[i, j + 1] * dm[i, j + 1] + alpha_y)
                    + omega_in[i, j - 1] * (cy2 * v[i, j - 1] * dm[i, j - 1] + alpha_y)
                )
                * inv_dm2[i, j]
            )


@njit(**_NJIT_PAR)
def _omega_step_flux(
    omega_out,
    omega_in,
    uhat,
    vhat,
    c_center,
    inv_dm2,
    cx2,
    cy2,
    alpha_x,
    alpha_y,
    nx,
    my,
):
    for i in prange(1, nx + 1):
        for j in range(1, my + 1):
            omega_out[i, j] = (
                omega_in[i, j] * c_center[i, j]
                + (
                    omega_in[i + 1, j] * (-cx2 * uhat[i + 1, j] + alpha_x)
                    + omega_in[i - 1, j] * (cx2 * uhat[i - 1, j] + alpha_x)
                    + omega_in[i, j + 1] * (-cy2 * vhat[i, j + 1] + alpha_y)
                    + omega_in[i, j - 1] * (cy2 * vhat[i, j - 1] + alpha_y)
                )
                * inv_dm2[i, j]
            )


@njit(fastmath=False, boundscheck=False, nogil=True, error_model="numpy")
def _boundaries_walls_std(
    omega,
    psi,
    u,
    v,
    nx,
    my,
    timestep,
    dt,
    boundary_layers,
    ia,
    ib,
    jet_amplitude,
    jet_frequency,
    jet_psi_coeff,
    wall_sqrt_x2p1,
    inv_2dyy_dm2_wall,
    inv_dx2_dm2_wall,
    psi_top,
    u_top,
    v_top,
    psi_left,
    psi_right,
    u_left,
    u_right,
    v_left,
    v_right,
):
    freq = math.sin(2.0 * FORTRAN_PI * jet_frequency * timestep * dt)
    jet_v = jet_amplitude * freq

    # Ordered lower/upper wall loop (preserves sequential v[p+1, 0] read in jet vorticity correction).
    for p in range(nx + 2):
        fi = p + 1
        psi_w = jet_psi_coeff[p] * freq
        psi[p, 0] = psi_w
        om_w = (7.0 * psi_w - 8.0 * psi[p, 1] + psi[p, 2]) * inv_2dyy_dm2_wall[p]
        u[p, 0] = 0.0
        if ia < fi < ib:
            v[p, 0] = jet_v
        else:
            v[p, 0] = 0.0
        if ia - 1 <= fi <= ib + 1:
            om_w += (
                v[p + 1, 0] * wall_sqrt_x2p1[p + 1] - v[p - 1, 0] * wall_sqrt_x2p1[p - 1]
            ) * inv_dx2_dm2_wall[p]
        omega[p, 0] = om_w

        omega[p, my + 1] = 0.0
        psi[p, my + 1] = psi_top[p]
        u[p, my + 1] = u_top[p]
        v[p, my + 1] = v_top[p]

    bl_end = boundary_layers
    if bl_end > my + 1:
        bl_end = my + 1
    if bl_end < 1:
        bl_end = 1

    for j in range(1, bl_end):
        omega[0, j] = omega[1, j]
        psi[0, j] = psi[1, j]
        u[0, j] = u[1, j]
        v[0, j] = v[1, j]
        omega[nx + 1, j] = omega[nx, j]
        psi[nx + 1, j] = psi[nx, j]
        u[nx + 1, j] = u[nx, j]
        v[nx + 1, j] = v[nx, j]

    for j in range(bl_end, my + 1):
        omega[0, j] = 0.0
        psi[0, j] = psi_left[j]
        u[0, j] = u_left[j]
        v[0, j] = v_left[j]
        omega[nx + 1, j] = 0.0
        psi[nx + 1, j] = psi_right[j]
        u[nx + 1, j] = u_right[j]
        v[nx + 1, j] = v_right[j]


@njit(**_NJIT_PAR)
def _interior_uv_std(psi, u, v, inv_dy2_dm, inv_dx2_dm, nx, my):
    for i in prange(1, nx + 1):
        for j in range(1, my + 1):
            u[i, j] = (psi[i, j + 1] - psi[i, j - 1]) * inv_dy2_dm[i, j]
            v[i, j] = -(psi[i + 1, j] - psi[i - 1, j]) * inv_dx2_dm[i, j]


@njit(fastmath=False, boundscheck=False, nogil=True, error_model="numpy")
def _boundaries_walls_flux(
    omega,
    psi,
    uhat,
    vhat,
    v_wall,
    dm_wall,
    nx,
    my,
    timestep,
    dt,
    boundary_layers,
    ia,
    ib,
    jet_amplitude,
    jet_frequency,
    jet_psi_coeff,
    wall_sqrt_x2p1,
    inv_2dyy_dm2_wall,
    inv_dx2_dm2_wall,
    psi_top,
    uhat_top,
    vhat_top,
    psi_left,
    psi_right,
    uhat_left,
    uhat_right,
    vhat_left,
    vhat_right,
    side_dm_ratio_left,
    side_dm_ratio_right,
):
    freq = math.sin(2.0 * FORTRAN_PI * jet_frequency * timestep * dt)
    jet_v = jet_amplitude * freq

    for p in range(nx + 2):
        fi = p + 1
        psi_w = jet_psi_coeff[p] * freq
        psi[p, 0] = psi_w
        om_w = (7.0 * psi_w - 8.0 * psi[p, 1] + psi[p, 2]) * inv_2dyy_dm2_wall[p]
        uhat[p, 0] = 0.0
        if ia < fi < ib:
            vw = jet_v
        else:
            vw = 0.0
        v_wall[p] = vw
        vhat[p, 0] = vw * dm_wall[p]
        if ia - 1 <= fi <= ib + 1:
            om_w += (
                v_wall[p + 1] * wall_sqrt_x2p1[p + 1] - v_wall[p - 1] * wall_sqrt_x2p1[p - 1]
            ) * inv_dx2_dm2_wall[p]
        omega[p, 0] = om_w

        omega[p, my + 1] = 0.0
        psi[p, my + 1] = psi_top[p]
        uhat[p, my + 1] = uhat_top[p]
        vhat[p, my + 1] = vhat_top[p]

    bl_end = boundary_layers
    if bl_end > my + 1:
        bl_end = my + 1
    if bl_end < 1:
        bl_end = 1

    for j in range(1, bl_end):
        rl = side_dm_ratio_left[j]
        rr = side_dm_ratio_right[j]
        omega[0, j] = omega[1, j]
        psi[0, j] = psi[1, j]
        uhat[0, j] = uhat[1, j] * rl
        vhat[0, j] = vhat[1, j] * rl
        omega[nx + 1, j] = omega[nx, j]
        psi[nx + 1, j] = psi[nx, j]
        uhat[nx + 1, j] = uhat[nx, j] * rr
        vhat[nx + 1, j] = vhat[nx, j] * rr

    for j in range(bl_end, my + 1):
        omega[0, j] = 0.0
        psi[0, j] = psi_left[j]
        uhat[0, j] = uhat_left[j]
        vhat[0, j] = vhat_left[j]
        omega[nx + 1, j] = 0.0
        psi[nx + 1, j] = psi_right[j]
        uhat[nx + 1, j] = uhat_right[j]
        vhat[nx + 1, j] = vhat_right[j]


@njit(**_NJIT_PAR)
def _interior_uv_flux(psi, uhat, vhat, inv_dy2, inv_dx2, nx, my):
    for i in prange(1, nx + 1):
        for j in range(1, my + 1):
            uhat[i, j] = (psi[i, j + 1] - psi[i, j - 1]) * inv_dy2
            vhat[i, j] = -(psi[i + 1, j] - psi[i - 1, j]) * inv_dx2


@njit(**_NJIT_PAR)
def _flux_init(u, v, dm, uhat, vhat, v_wall):
    nx2 = u.shape[0]
    my2 = u.shape[1]
    for i in prange(nx2):
        v_wall[i] = v[i, 0]
        for j in range(my2):
            d = dm[i, j]
            uhat[i, j] = u[i, j] * d
            vhat[i, j] = v[i, j] * d


@njit(**_NJIT_PAR)
def _flux_reconstruct(u, v, inv_dm, uhat, vhat, v_wall):
    nx2 = u.shape[0]
    my2 = u.shape[1]
    for i in prange(nx2):
        for j in range(my2):
            id_ = inv_dm[i, j]
            u[i, j] = uhat[i, j] * id_
            v[i, j] = vhat[i, j] * id_
        v[i, 0] = v_wall[i]


@njit(**_NJIT_PAR)
def _extrapolate_psi(psi, psi_prev, local_timestep, nx, my):
    if local_timestep == 1:
        for i in prange(1, nx + 1):
            for j in range(1, my + 1):
                psi_prev[i, j] = psi[i, j]
    else:
        for i in prange(1, nx + 1):
            for j in range(1, my + 1):
                cur = psi[i, j]
                psi[i, j] = 2.0 * cur - psi_prev[i, j]
                psi_prev[i, j] = cur


@njit(**_NJIT_SER)
def _exact_residual_inf_f64(psi, omega, dxx_dm2, kappa2, nx, my):
    diag = 2.0 * (1.0 + kappa2)
    mx = 0.0
    for i in range(1, nx + 1):
        for j in range(1, my + 1):
            r = abs(
                psi[i + 1, j]
                + psi[i - 1, j]
                + kappa2 * (psi[i, j + 1] + psi[i, j - 1])
                - diag * psi[i, j]
                + omega[i, j] * dxx_dm2[i, j]
            )
            if r > mx:
                mx = r
    return mx


@njit(**_NJIT_PAR)
def _residual_exceeds_f64(u, src, kappa2, tol, nx, my):
    diag = 2.0 * (1.0 + kappa2)
    cnt = 0
    for i in prange(1, nx + 1):
        rc = 0
        for j in range(1, my + 1):
            r = abs(
                u[i + 1, j]
                + u[i - 1, j]
                + kappa2 * (u[i, j + 1] + u[i, j - 1])
                - diag * u[i, j]
                + src[i, j]
            )
            rc += r > tol
        cnt += rc
    return cnt


@njit(**_NJIT_PAR)
def _residual_exceeds_f32(u, src, kappa2, tol, nx, my):
    diag = np.float32(2.0) * (np.float32(1.0) + kappa2)
    cnt = 0
    for i in prange(1, nx + 1):
        rc = 0
        for j in range(1, my + 1):
            r = abs(
                u[i + 1, j]
                + u[i - 1, j]
                + kappa2 * (u[i, j + 1] + u[i, j - 1])
                - diag * u[i, j]
                + src[i, j]
            )
            rc += r > tol
        cnt += rc
    return cnt


@njit(**_NJIT_SER)
def _residual_inf_f32(u, src, kappa2, nx, my):
    diag = np.float32(2.0) * (np.float32(1.0) + kappa2)
    mx = np.float32(0.0)
    for i in range(1, nx + 1):
        for j in range(1, my + 1):
            r = abs(
                u[i + 1, j]
                + u[i - 1, j]
                + kappa2 * (u[i, j + 1] + u[i, j - 1])
                - diag * u[i, j]
                + src[i, j]
            )
            if r > mx:
                mx = r
    return float(mx)


@njit(**_NJIT_PAR)
def _compute_src_f64(src, omega, dxx_dm2, nx, my):
    for i in prange(1, nx + 1):
        for j in range(1, my + 1):
            src[i, j] = omega[i, j] * dxx_dm2[i, j]


@njit(**_NJIT_PAR)
def _compute_residual_to_padded_f32(psi, omega, dxx_dm2, kappa2, src32, tol32, nx, my):
    diag = 2.0 * (1.0 + kappa2)
    cnt = 0
    for i in prange(1, nx + 1):
        rc = 0
        for j in range(1, my + 1):
            r = (
                omega[i, j] * dxx_dm2[i, j]
                + psi[i + 1, j]
                + psi[i - 1, j]
                + kappa2 * (psi[i, j + 1] + psi[i, j - 1])
                - diag * psi[i, j]
            )
            v = np.float32(r)
            src32[i, j] = v
            rc += abs(v) > tol32
        cnt += rc
    return cnt


@njit(**_NJIT_PAR)
def _compute_residual_to_packed_f32(psi, omega, dxx_dm2, kappa2, buf32, scale, nx, my):
    diag = 2.0 * (1.0 + kappa2)
    for i in prange(1, nx + 1):
        im1 = i - 1
        for j in range(1, my + 1):
            r = (
                omega[i, j] * dxx_dm2[i, j]
                + psi[i + 1, j]
                + psi[i - 1, j]
                + kappa2 * (psi[i, j + 1] + psi[i, j - 1])
                - diag * psi[i, j]
            )
            buf32[im1, j - 1] = np.float32(r * scale)


@njit(**_NJIT_PAR)
def _accumulate_padded_f32(psi, d32, nx, my):
    for i in prange(1, nx + 1):
        for j in range(1, my + 1):
            psi[i, j] += np.float64(d32[i, j])


@njit(**_NJIT_PAR)
def _accumulate_packed_f32(psi, buf32, nx, my):
    for i in prange(1, nx + 1):
        im1 = i - 1
        for j in range(1, my + 1):
            psi[i, j] += np.float64(buf32[im1, j - 1])


@njit(**_NJIT_PAR)
def _zero_interior_f32(arr, nx, my):
    z = np.float32(0.0)
    for i in prange(1, nx + 1):
        for j in range(1, my + 1):
            arr[i, j] = z


@njit(**_NJIT_SER)
def _copy_boundaries_f64(dst, src, nx, my):
    for j in range(my + 2):
        dst[0, j] = src[0, j]
        dst[nx + 1, j] = src[nx + 1, j]
    for i in range(1, nx + 1):
        dst[i, 0] = src[i, 0]
        dst[i, my + 1] = src[i, my + 1]


@njit(**_NJIT_PAR)
def _copy_full_f64(dst, src, nx2, my2):
    for i in prange(nx2):
        for j in range(my2):
            dst[i, j] = src[i, j]


@njit(**_NJIT_PAR)
def _copy_interior_f64(dst, src, nx, my):
    for i in prange(1, nx + 1):
        for j in range(1, my + 1):
            dst[i, j] = src[i, j]


# =============================================================================
# Solver 1: Jacobi (f64 and f32 delta-formulation)
# =============================================================================


@njit(**_NJIT_PAR)
def _solve_jacobi_f64(psi, psi_buf, src_ka, omega, dxx_dm2, kappa_a, kappa2, tol, max_iter, nx, my):
    ka = kappa_a
    ka_k2 = kappa_a * kappa2
    for i in prange(1, nx + 1):
        for j in range(1, my + 1):
            src_ka[i, j] = ka * omega[i, j] * dxx_dm2[i, j]
    for j in range(my + 2):
        psi_buf[0, j] = psi[0, j]
        psi_buf[nx + 1, j] = psi[nx + 1, j]
    for i in range(1, nx + 1):
        psi_buf[i, 0] = psi[i, 0]
        psi_buf[i, my + 1] = psi[i, my + 1]

    a = psi
    b = psi_buf
    count = 0
    while True:
        if count >= max_iter:
            raise RuntimeError("jacobi f64 did not converge")
        cnt = 0
        for i in prange(1, nx + 1):
            rc = 0
            for j in range(1, my + 1):
                val = src_ka[i, j] + ka * (a[i + 1, j] + a[i - 1, j]) + ka_k2 * (a[i, j + 1] + a[i, j - 1])
                b[i, j] = val
                rc += abs(val - a[i, j]) > tol
            cnt += rc
        a, b = b, a
        count += 1
        if cnt == 0:
            break

    if (count & 1) == 1:
        for i in prange(1, nx + 1):
            for j in range(1, my + 1):
                psi[i, j] = a[i, j]
    return count


@njit(**_NJIT_PAR)
def _solve_jacobi_f32(psi, d32_a, d32_b, src_ka32, omega, dxx_dm2, kappa_a, kappa2, tol, max_iter, nx, my):
    diag = 2.0 * (1.0 + kappa2)
    ka32 = np.float32(kappa_a)
    ka_k2_32 = np.float32(kappa_a * kappa2)
    tol32 = np.float32(tol)

    # Fuse exact FP64 residual with sweep 1 (initial delta_psi == 0 -> d32_a = kappa_a * r).
    cnt = 0
    for i in prange(1, nx + 1):
        rc = 0
        for j in range(1, my + 1):
            r = (
                omega[i, j] * dxx_dm2[i, j]
                + psi[i + 1, j]
                + psi[i - 1, j]
                + kappa2 * (psi[i, j + 1] + psi[i, j - 1])
                - diag * psi[i, j]
            )
            v = np.float32(kappa_a * r)
            src_ka32[i, j] = v
            d32_a[i, j] = v
            rc += abs(v) > tol32
        cnt += rc

    count = 1
    a = d32_a
    b = d32_b
    while cnt > 0:
        if count >= max_iter:
            raise RuntimeError("jacobi f32 did not converge")
        cnt = 0
        for i in prange(1, nx + 1):
            rc = 0
            for j in range(1, my + 1):
                val = src_ka32[i, j] + ka32 * (a[i + 1, j] + a[i - 1, j]) + ka_k2_32 * (a[i, j + 1] + a[i, j - 1])
                b[i, j] = val
                rc += abs(val - a[i, j]) > tol32
            cnt += rc
        a, b = b, a
        count += 1

    for i in prange(1, nx + 1):
        for j in range(1, my + 1):
            psi[i, j] += np.float64(a[i, j])
    return count


# =============================================================================
# Solver 2: Red-Black SOR (f64 and f32 delta-formulation)
# =============================================================================


@njit(**_NJIT_PAR)
def _rbsor_8sweeps_f64(u, src, k2, ka_om, om1, nx, my):
    for _ in range(8):
        for color in range(2):
            for i in prange(1, nx + 1):
                j_start = 1 + ((i + color) & 1)
                for j in range(j_start, my + 1, 2):
                    u[i, j] = om1 * u[i, j] + ka_om * (
                        src[i, j] + u[i + 1, j] + u[i - 1, j] + k2 * (u[i, j + 1] + u[i, j - 1])
                    )


@njit(**_NJIT_PAR)
def _rbsor_8sweeps_f32(u, src, k2, ka_om, om1, nx, my):
    for _ in range(8):
        for color in range(2):
            for i in prange(1, nx + 1):
                j_start = 1 + ((i + color) & 1)
                for j in range(j_start, my + 1, 2):
                    u[i, j] = om1 * u[i, j] + ka_om * (
                        src[i, j] + u[i + 1, j] + u[i - 1, j] + k2 * (u[i, j + 1] + u[i, j - 1])
                    )


@njit(**_NJIT_SER)
def _solve_rbsor_f64(psi, src, omega, dxx_dm2, kappa_a, kappa2, omega_sor, tol, max_iter, nx, my):
    _compute_src_f64(src, omega, dxx_dm2, nx, my)
    if _residual_exceeds_f64(psi, src, kappa2, tol, nx, my) == 0:
        return 0

    ka_om = kappa_a * omega_sor
    om1 = 1.0 - omega_sor
    count = 0
    while True:
        if count >= max_iter:
            raise RuntimeError("rbsor f64 did not converge")
        _rbsor_8sweeps_f64(psi, src, kappa2, ka_om, om1, nx, my)
        count += 8
        if _residual_exceeds_f64(psi, src, kappa2, tol, nx, my) == 0:
            break
    return count


@njit(**_NJIT_SER)
def _solve_rbsor_f32(psi, d32, src32, omega, dxx_dm2, kappa_a, kappa2, omega_sor, tol, max_iter, nx, my):
    k2_32 = np.float32(kappa2)
    tol32 = np.float32(tol)
    if _compute_residual_to_padded_f32(psi, omega, dxx_dm2, kappa2, src32, tol32, nx, my) == 0:
        return 0

    _zero_interior_f32(d32, nx, my)
    ka_om32 = np.float32(kappa_a * omega_sor)
    om1_32 = np.float32(1.0 - omega_sor)
    count = 0
    prev_res = 1.0e30
    stagnant = 0
    while True:
        if count >= max_iter:
            raise RuntimeError("rbsor f32 did not converge")
        _rbsor_8sweeps_f32(d32, src32, k2_32, ka_om32, om1_32, nx, my)
        count += 8
        if _residual_exceeds_f32(d32, src32, k2_32, tol32, nx, my) == 0:
            break
        if count >= 900 and (count & 63) == 0:
            cur_res = _residual_inf_f32(d32, src32, k2_32, nx, my)
            if cur_res >= 0.995 * prev_res:
                stagnant += 1
                if stagnant >= 2:
                    break
            else:
                stagnant = 0
            prev_res = cur_res

    _accumulate_padded_f32(psi, d32, nx, my)
    return count


# =============================================================================
# Solver 3: 4-Way Interleaved Parallel Red-Black Y-Line SOR (f64 and f32)
# =============================================================================


def _make_thomas_y_factors(my: int, kappa2: float) -> tuple[np.ndarray, np.ndarray]:
    """Precompute Thomas LU factors for -k2*u[j-1] + 2*(1+k2)*u[j] - k2*u[j+1] = rhs."""
    b = 2.0 * (1.0 + kappa2)
    inv_d = np.empty(my, dtype=np.float64)
    g = np.empty(my, dtype=np.float64)
    inv_d[0] = 1.0 / b
    g[0] = kappa2 * inv_d[0]
    for j in range(1, my):
        inv_d[j] = 1.0 / (b - kappa2 * g[j - 1])
        g[j] = kappa2 * inv_d[j]
    return inv_d, g


@njit(**_NJIT_PAR)
def _yline_rb_sweep_par_f64(u, src, k2, inv_d, g, z_all, omega_sor, homogeneous_bc, nsweeps):
    """Parallel 4-way interleaved Red-Black Y-Line SOR sweep in float64."""
    nx = u.shape[0] - 2
    my = u.shape[1] - 2
    om1 = 1.0 - omega_sor
    for _ in range(nsweeps):
        for color in range(2):
            n_lines = (nx + 1 - color) // 2
            n_grp = (n_lines + 3) // 4
            for grp in prange(n_grp):
                i = 1 + color + 8 * grp
                if i + 6 <= nx:
                    i0 = i
                    i1 = i + 2
                    i2 = i + 4
                    i3 = i + 6
                    id0 = inv_d[0]
                    r0 = src[i0, 1] + u[i0 - 1, 1] + u[i0 + 1, 1]
                    r1 = src[i1, 1] + u[i1 - 1, 1] + u[i1 + 1, 1]
                    r2 = src[i2, 1] + u[i2 - 1, 1] + u[i2 + 1, 1]
                    r3 = src[i3, 1] + u[i3 - 1, 1] + u[i3 + 1, 1]
                    if not homogeneous_bc:
                        r0 += k2 * u[i0, 0]
                        r1 += k2 * u[i1, 0]
                        r2 += k2 * u[i2, 0]
                        r3 += k2 * u[i3, 0]
                    p0 = r0 * id0
                    p1 = r1 * id0
                    p2 = r2 * id0
                    p3 = r3 * id0
                    z_all[i0, 0] = p0
                    z_all[i1, 0] = p1
                    z_all[i2, 0] = p2
                    z_all[i3, 0] = p3
                    for j in range(2, my):
                        idj = inv_d[j - 1]
                        p0 = (src[i0, j] + u[i0 - 1, j] + u[i0 + 1, j] + k2 * p0) * idj
                        p1 = (src[i1, j] + u[i1 - 1, j] + u[i1 + 1, j] + k2 * p1) * idj
                        p2 = (src[i2, j] + u[i2 - 1, j] + u[i2 + 1, j] + k2 * p2) * idj
                        p3 = (src[i3, j] + u[i3 - 1, j] + u[i3 + 1, j] + k2 * p3) * idj
                        z_all[i0, j - 1] = p0
                        z_all[i1, j - 1] = p1
                        z_all[i2, j - 1] = p2
                        z_all[i3, j - 1] = p3
                    if my >= 2:
                        idm = inv_d[my - 1]
                        rm0 = src[i0, my] + u[i0 - 1, my] + u[i0 + 1, my] + k2 * p0
                        rm1 = src[i1, my] + u[i1 - 1, my] + u[i1 + 1, my] + k2 * p1
                        rm2 = src[i2, my] + u[i2 - 1, my] + u[i2 + 1, my] + k2 * p2
                        rm3 = src[i3, my] + u[i3 - 1, my] + u[i3 + 1, my] + k2 * p3
                        if not homogeneous_bc:
                            rm0 += k2 * u[i0, my + 1]
                            rm1 += k2 * u[i1, my + 1]
                            rm2 += k2 * u[i2, my + 1]
                            rm3 += k2 * u[i3, my + 1]
                        p0 = rm0 * idm
                        p1 = rm1 * idm
                        p2 = rm2 * idm
                        p3 = rm3 * idm
                    u[i0, my] = om1 * u[i0, my] + omega_sor * p0
                    u[i1, my] = om1 * u[i1, my] + omega_sor * p1
                    u[i2, my] = om1 * u[i2, my] + omega_sor * p2
                    u[i3, my] = om1 * u[i3, my] + omega_sor * p3
                    for j in range(my - 1, 0, -1):
                        gj = g[j - 1]
                        p0 = z_all[i0, j - 1] + gj * p0
                        p1 = z_all[i1, j - 1] + gj * p1
                        p2 = z_all[i2, j - 1] + gj * p2
                        p3 = z_all[i3, j - 1] + gj * p3
                        u[i0, j] = om1 * u[i0, j] + omega_sor * p0
                        u[i1, j] = om1 * u[i1, j] + omega_sor * p1
                        u[i2, j] = om1 * u[i2, j] + omega_sor * p2
                        u[i3, j] = om1 * u[i3, j] + omega_sor * p3
                else:
                    ii = i
                    while ii <= nx:
                        r0 = src[ii, 1] + u[ii - 1, 1] + u[ii + 1, 1]
                        if not homogeneous_bc:
                            r0 += k2 * u[ii, 0]
                        p0 = r0 * inv_d[0]
                        z_all[ii, 0] = p0
                        for j in range(2, my):
                            p0 = (src[ii, j] + u[ii - 1, j] + u[ii + 1, j] + k2 * p0) * inv_d[j - 1]
                            z_all[ii, j - 1] = p0
                        if my >= 2:
                            rm0 = src[ii, my] + u[ii - 1, my] + u[ii + 1, my] + k2 * p0
                            if not homogeneous_bc:
                                rm0 += k2 * u[ii, my + 1]
                            p0 = rm0 * inv_d[my - 1]
                        u[ii, my] = om1 * u[ii, my] + omega_sor * p0
                        for j in range(my - 1, 0, -1):
                            p0 = z_all[ii, j - 1] + g[j - 1] * p0
                            u[ii, j] = om1 * u[ii, j] + omega_sor * p0
                        ii += 2


@njit(**_NJIT_PAR)
def _yline_rb_sweep_par_f32(u, src, k2, inv_d, g, z_all, omega_sor, nsweeps):
    """Parallel homogeneous-BC 4-way interleaved Red-Black Y-Line SOR sweep in float32."""
    nx = u.shape[0] - 2
    my = u.shape[1] - 2
    om1 = np.float32(1.0) - omega_sor
    for _ in range(nsweeps):
        for color in range(2):
            n_lines = (nx + 1 - color) // 2
            n_grp = (n_lines + 3) // 4
            for grp in prange(n_grp):
                i = 1 + color + 8 * grp
                if i + 6 <= nx:
                    i0 = i
                    i1 = i + 2
                    i2 = i + 4
                    i3 = i + 6
                    id0 = inv_d[0]
                    p0 = (src[i0, 1] + u[i0 - 1, 1] + u[i0 + 1, 1]) * id0
                    p1 = (src[i1, 1] + u[i1 - 1, 1] + u[i1 + 1, 1]) * id0
                    p2 = (src[i2, 1] + u[i2 - 1, 1] + u[i2 + 1, 1]) * id0
                    p3 = (src[i3, 1] + u[i3 - 1, 1] + u[i3 + 1, 1]) * id0
                    z_all[i0, 0] = p0
                    z_all[i1, 0] = p1
                    z_all[i2, 0] = p2
                    z_all[i3, 0] = p3
                    for j in range(2, my + 1):
                        idj = inv_d[j - 1]
                        p0 = (src[i0, j] + u[i0 - 1, j] + u[i0 + 1, j] + k2 * p0) * idj
                        p1 = (src[i1, j] + u[i1 - 1, j] + u[i1 + 1, j] + k2 * p1) * idj
                        p2 = (src[i2, j] + u[i2 - 1, j] + u[i2 + 1, j] + k2 * p2) * idj
                        p3 = (src[i3, j] + u[i3 - 1, j] + u[i3 + 1, j] + k2 * p3) * idj
                        z_all[i0, j - 1] = p0
                        z_all[i1, j - 1] = p1
                        z_all[i2, j - 1] = p2
                        z_all[i3, j - 1] = p3
                    u[i0, my] = om1 * u[i0, my] + omega_sor * p0
                    u[i1, my] = om1 * u[i1, my] + omega_sor * p1
                    u[i2, my] = om1 * u[i2, my] + omega_sor * p2
                    u[i3, my] = om1 * u[i3, my] + omega_sor * p3
                    for j in range(my - 1, 0, -1):
                        gj = g[j - 1]
                        p0 = z_all[i0, j - 1] + gj * p0
                        p1 = z_all[i1, j - 1] + gj * p1
                        p2 = z_all[i2, j - 1] + gj * p2
                        p3 = z_all[i3, j - 1] + gj * p3
                        u[i0, j] = om1 * u[i0, j] + omega_sor * p0
                        u[i1, j] = om1 * u[i1, j] + omega_sor * p1
                        u[i2, j] = om1 * u[i2, j] + omega_sor * p2
                        u[i3, j] = om1 * u[i3, j] + omega_sor * p3
                else:
                    ii = i
                    while ii <= nx:
                        p0 = (src[ii, 1] + u[ii - 1, 1] + u[ii + 1, 1]) * inv_d[0]
                        z_all[ii, 0] = p0
                        for j in range(2, my + 1):
                            p0 = (src[ii, j] + u[ii - 1, j] + u[ii + 1, j] + k2 * p0) * inv_d[j - 1]
                            z_all[ii, j - 1] = p0
                        u[ii, my] = om1 * u[ii, my] + omega_sor * p0
                        for j in range(my - 1, 0, -1):
                            p0 = z_all[ii, j - 1] + g[j - 1] * p0
                            u[ii, j] = om1 * u[ii, j] + omega_sor * p0
                        ii += 2


@njit(**_NJIT_SER)
def _yline_rb_sweep_ser_f64(u, src, k2, inv_d, g, z4, omega_sor, homogeneous_bc, nsweeps):
    """Zero-barrier serial 4-way Y-Line RB sweep for coarse multigrid levels (float64)."""
    nx = u.shape[0] - 2
    my = u.shape[1] - 2
    om1 = 1.0 - omega_sor
    for _ in range(nsweeps):
        for color in range(2):
            i = 1 + color
            while i + 6 <= nx:
                i0 = i
                i1 = i + 2
                i2 = i + 4
                i3 = i + 6
                id0 = inv_d[0]
                r0 = src[i0, 1] + u[i0 - 1, 1] + u[i0 + 1, 1]
                r1 = src[i1, 1] + u[i1 - 1, 1] + u[i1 + 1, 1]
                r2 = src[i2, 1] + u[i2 - 1, 1] + u[i2 + 1, 1]
                r3 = src[i3, 1] + u[i3 - 1, 1] + u[i3 + 1, 1]
                if not homogeneous_bc:
                    r0 += k2 * u[i0, 0]
                    r1 += k2 * u[i1, 0]
                    r2 += k2 * u[i2, 0]
                    r3 += k2 * u[i3, 0]
                p0 = r0 * id0
                p1 = r1 * id0
                p2 = r2 * id0
                p3 = r3 * id0
                z4[0, 0] = p0
                z4[0, 1] = p1
                z4[0, 2] = p2
                z4[0, 3] = p3
                for j in range(2, my):
                    idj = inv_d[j - 1]
                    p0 = (src[i0, j] + u[i0 - 1, j] + u[i0 + 1, j] + k2 * p0) * idj
                    p1 = (src[i1, j] + u[i1 - 1, j] + u[i1 + 1, j] + k2 * p1) * idj
                    p2 = (src[i2, j] + u[i2 - 1, j] + u[i2 + 1, j] + k2 * p2) * idj
                    p3 = (src[i3, j] + u[i3 - 1, j] + u[i3 + 1, j] + k2 * p3) * idj
                    z4[j - 1, 0] = p0
                    z4[j - 1, 1] = p1
                    z4[j - 1, 2] = p2
                    z4[j - 1, 3] = p3
                if my >= 2:
                    idm = inv_d[my - 1]
                    rm0 = src[i0, my] + u[i0 - 1, my] + u[i0 + 1, my] + k2 * p0
                    rm1 = src[i1, my] + u[i1 - 1, my] + u[i1 + 1, my] + k2 * p1
                    rm2 = src[i2, my] + u[i2 - 1, my] + u[i2 + 1, my] + k2 * p2
                    rm3 = src[i3, my] + u[i3 - 1, my] + u[i3 + 1, my] + k2 * p3
                    if not homogeneous_bc:
                        rm0 += k2 * u[i0, my + 1]
                        rm1 += k2 * u[i1, my + 1]
                        rm2 += k2 * u[i2, my + 1]
                        rm3 += k2 * u[i3, my + 1]
                    p0 = rm0 * idm
                    p1 = rm1 * idm
                    p2 = rm2 * idm
                    p3 = rm3 * idm
                u[i0, my] = om1 * u[i0, my] + omega_sor * p0
                u[i1, my] = om1 * u[i1, my] + omega_sor * p1
                u[i2, my] = om1 * u[i2, my] + omega_sor * p2
                u[i3, my] = om1 * u[i3, my] + omega_sor * p3
                for j in range(my - 1, 0, -1):
                    gj = g[j - 1]
                    p0 = z4[j - 1, 0] + gj * p0
                    p1 = z4[j - 1, 1] + gj * p1
                    p2 = z4[j - 1, 2] + gj * p2
                    p3 = z4[j - 1, 3] + gj * p3
                    u[i0, j] = om1 * u[i0, j] + omega_sor * p0
                    u[i1, j] = om1 * u[i1, j] + omega_sor * p1
                    u[i2, j] = om1 * u[i2, j] + omega_sor * p2
                    u[i3, j] = om1 * u[i3, j] + omega_sor * p3
                i += 8
            while i <= nx:
                r0 = src[i, 1] + u[i - 1, 1] + u[i + 1, 1]
                if not homogeneous_bc:
                    r0 += k2 * u[i, 0]
                p0 = r0 * inv_d[0]
                z4[0, 0] = p0
                for j in range(2, my):
                    p0 = (src[i, j] + u[i - 1, j] + u[i + 1, j] + k2 * p0) * inv_d[j - 1]
                    z4[j - 1, 0] = p0
                if my >= 2:
                    rm0 = src[i, my] + u[i - 1, my] + u[i + 1, my] + k2 * p0
                    if not homogeneous_bc:
                        rm0 += k2 * u[i, my + 1]
                    p0 = rm0 * inv_d[my - 1]
                u[i, my] = om1 * u[i, my] + omega_sor * p0
                for j in range(my - 1, 0, -1):
                    p0 = z4[j - 1, 0] + g[j - 1] * p0
                    u[i, j] = om1 * u[i, j] + omega_sor * p0
                i += 2


@njit(**_NJIT_SER)
def _yline_rb_sweep_ser_f32(u, src, k2, inv_d, g, z4, omega_sor, nsweeps):
    """Zero-barrier serial 4-way Y-Line RB sweep for coarse multigrid levels (float32)."""
    nx = u.shape[0] - 2
    my = u.shape[1] - 2
    om1 = np.float32(1.0) - omega_sor
    for _ in range(nsweeps):
        for color in range(2):
            i = 1 + color
            while i + 6 <= nx:
                i0 = i
                i1 = i + 2
                i2 = i + 4
                i3 = i + 6
                id0 = inv_d[0]
                p0 = (src[i0, 1] + u[i0 - 1, 1] + u[i0 + 1, 1]) * id0
                p1 = (src[i1, 1] + u[i1 - 1, 1] + u[i1 + 1, 1]) * id0
                p2 = (src[i2, 1] + u[i2 - 1, 1] + u[i2 + 1, 1]) * id0
                p3 = (src[i3, 1] + u[i3 - 1, 1] + u[i3 + 1, 1]) * id0
                z4[0, 0] = p0
                z4[0, 1] = p1
                z4[0, 2] = p2
                z4[0, 3] = p3
                for j in range(2, my + 1):
                    idj = inv_d[j - 1]
                    p0 = (src[i0, j] + u[i0 - 1, j] + u[i0 + 1, j] + k2 * p0) * idj
                    p1 = (src[i1, j] + u[i1 - 1, j] + u[i1 + 1, j] + k2 * p1) * idj
                    p2 = (src[i2, j] + u[i2 - 1, j] + u[i2 + 1, j] + k2 * p2) * idj
                    p3 = (src[i3, j] + u[i3 - 1, j] + u[i3 + 1, j] + k2 * p3) * idj
                    z4[j - 1, 0] = p0
                    z4[j - 1, 1] = p1
                    z4[j - 1, 2] = p2
                    z4[j - 1, 3] = p3
                u[i0, my] = om1 * u[i0, my] + omega_sor * p0
                u[i1, my] = om1 * u[i1, my] + omega_sor * p1
                u[i2, my] = om1 * u[i2, my] + omega_sor * p2
                u[i3, my] = om1 * u[i3, my] + omega_sor * p3
                for j in range(my - 1, 0, -1):
                    gj = g[j - 1]
                    p0 = z4[j - 1, 0] + gj * p0
                    p1 = z4[j - 1, 1] + gj * p1
                    p2 = z4[j - 1, 2] + gj * p2
                    p3 = z4[j - 1, 3] + gj * p3
                    u[i0, j] = om1 * u[i0, j] + omega_sor * p0
                    u[i1, j] = om1 * u[i1, j] + omega_sor * p1
                    u[i2, j] = om1 * u[i2, j] + omega_sor * p2
                    u[i3, j] = om1 * u[i3, j] + omega_sor * p3
                i += 8
            while i <= nx:
                p0 = (src[i, 1] + u[i - 1, 1] + u[i + 1, 1]) * inv_d[0]
                z4[0, 0] = p0
                for j in range(2, my + 1):
                    p0 = (src[i, j] + u[i - 1, j] + u[i + 1, j] + k2 * p0) * inv_d[j - 1]
                    z4[j - 1, 0] = p0
                u[i, my] = om1 * u[i, my] + omega_sor * p0
                for j in range(my - 1, 0, -1):
                    p0 = z4[j - 1, 0] + g[j - 1] * p0
                    u[i, j] = om1 * u[i, j] + omega_sor * p0
                i += 2


@njit(**_NJIT_SER)
def _solve_linesor_f64(psi, src, omega, dxx_dm2, kappa2, inv_d, g, z_all, omega_line, tol, max_iter, nx, my):
    _compute_src_f64(src, omega, dxx_dm2, nx, my)
    if _residual_exceeds_f64(psi, src, kappa2, tol, nx, my) == 0:
        return 0

    count = 0
    while True:
        if count >= max_iter:
            raise RuntimeError("linesor f64 did not converge")
        _yline_rb_sweep_par_f64(psi, src, kappa2, inv_d, g, z_all, omega_line, False, 4)
        count += 4
        if _residual_exceeds_f64(psi, src, kappa2, tol, nx, my) == 0:
            break
    return count


@njit(**_NJIT_SER)
def _solve_linesor_f32(
    psi, d32, src32, omega, dxx_dm2, kappa2, inv_d32, g32, z_all32, omega_line, tol, max_iter, nx, my
):
    k2_32 = np.float32(kappa2)
    tol32 = np.float32(tol)
    if _compute_residual_to_padded_f32(psi, omega, dxx_dm2, kappa2, src32, tol32, nx, my) == 0:
        return 0

    _zero_interior_f32(d32, nx, my)
    om_l32 = np.float32(omega_line)
    count = 0
    prev_res = 1.0e30
    stagnant = 0
    while True:
        if count >= max_iter:
            raise RuntimeError("linesor f32 did not converge")
        _yline_rb_sweep_par_f32(d32, src32, k2_32, inv_d32, g32, z_all32, om_l32, 4)
        count += 4
        if _residual_exceeds_f32(d32, src32, k2_32, tol32, nx, my) == 0:
            break
        if count >= 96 and (count & 15) == 0:
            cur_res = _residual_inf_f32(d32, src32, k2_32, nx, my)
            if cur_res >= 0.99 * prev_res:
                stagnant += 1
                if stagnant >= 2:
                    break
            else:
                stagnant = 0
            prev_res = cur_res

    _accumulate_padded_f32(psi, d32, nx, my)
    return count


# =============================================================================
# Solver 4: Geometric Multigrid V(1,1) with Full Coarsening + Y-Line RB Smoother
# =============================================================================


@njit(**_NJIT_PAR)
def _restrict_fw_par_f64(u_f, src_f, k2, src_c, r_buf):
    nxf = u_f.shape[0] - 2
    myf = u_f.shape[1] - 2
    nxc = src_c.shape[0] - 2
    myc = src_c.shape[1] - 2
    diag = 2.0 * (1.0 + k2)
    for i in prange(1, nxf + 1):
        for j in range(1, myf + 1):
            r_buf[i, j] = (
                u_f[i + 1, j]
                + u_f[i - 1, j]
                + k2 * (u_f[i, j + 1] + u_f[i, j - 1])
                - diag * u_f[i, j]
                + src_f[i, j]
            )
    for I in prange(1, nxc + 1):
        fi = 2 * I
        for J in range(1, myc + 1):
            fj = 2 * J
            src_c[I, J] = 0.25 * (
                4.0 * r_buf[fi, fj]
                + 2.0 * (r_buf[fi - 1, fj] + r_buf[fi + 1, fj] + r_buf[fi, fj - 1] + r_buf[fi, fj + 1])
                + (r_buf[fi - 1, fj - 1] + r_buf[fi - 1, fj + 1] + r_buf[fi + 1, fj - 1] + r_buf[fi + 1, fj + 1])
            )


@njit(**_NJIT_SER)
def _restrict_fw_ser_f64(u_f, src_f, k2, src_c, r_buf):
    nxf = u_f.shape[0] - 2
    myf = u_f.shape[1] - 2
    nxc = src_c.shape[0] - 2
    myc = src_c.shape[1] - 2
    diag = 2.0 * (1.0 + k2)
    for i in range(1, nxf + 1):
        for j in range(1, myf + 1):
            r_buf[i, j] = (
                u_f[i + 1, j]
                + u_f[i - 1, j]
                + k2 * (u_f[i, j + 1] + u_f[i, j - 1])
                - diag * u_f[i, j]
                + src_f[i, j]
            )
    for I in range(1, nxc + 1):
        fi = 2 * I
        for J in range(1, myc + 1):
            fj = 2 * J
            src_c[I, J] = 0.25 * (
                4.0 * r_buf[fi, fj]
                + 2.0 * (r_buf[fi - 1, fj] + r_buf[fi + 1, fj] + r_buf[fi, fj - 1] + r_buf[fi, fj + 1])
                + (r_buf[fi - 1, fj - 1] + r_buf[fi - 1, fj + 1] + r_buf[fi + 1, fj - 1] + r_buf[fi + 1, fj + 1])
            )


@njit(**_NJIT_PAR)
def _prolong_add_par_f64(u_f, u_c):
    nxc = u_c.shape[0] - 2
    myc = u_c.shape[1] - 2
    for I in prange(0, nxc + 1):
        fi = 2 * I
        if I > 0:
            for J in range(1, myc + 1):
                fj = 2 * J
                u_f[fi, fj] += u_c[I, J]
            for J in range(0, myc + 1):
                fj = 2 * J
                u_f[fi, fj + 1] += 0.5 * (u_c[I, J] + u_c[I, J + 1])
        for J in range(1, myc + 1):
            fj = 2 * J
            u_f[fi + 1, fj] += 0.5 * (u_c[I, J] + u_c[I + 1, J])
        for J in range(0, myc + 1):
            fj = 2 * J
            u_f[fi + 1, fj + 1] += 0.25 * (u_c[I, J] + u_c[I + 1, J] + u_c[I, J + 1] + u_c[I + 1, J + 1])


@njit(**_NJIT_SER)
def _prolong_add_ser_f64(u_f, u_c):
    nxc = u_c.shape[0] - 2
    myc = u_c.shape[1] - 2
    for I in range(0, nxc + 1):
        fi = 2 * I
        if I > 0:
            for J in range(1, myc + 1):
                fj = 2 * J
                u_f[fi, fj] += u_c[I, J]
            for J in range(0, myc + 1):
                fj = 2 * J
                u_f[fi, fj + 1] += 0.5 * (u_c[I, J] + u_c[I, J + 1])
        for J in range(1, myc + 1):
            fj = 2 * J
            u_f[fi + 1, fj] += 0.5 * (u_c[I, J] + u_c[I + 1, J])
        for J in range(0, myc + 1):
            fj = 2 * J
            u_f[fi + 1, fj + 1] += 0.25 * (u_c[I, J] + u_c[I + 1, J] + u_c[I, J + 1] + u_c[I + 1, J + 1])


@njit(**_NJIT_PAR)
def _restrict_fw_par_f32(u_f, src_f, k2, src_c, r_buf):
    nxf = u_f.shape[0] - 2
    myf = u_f.shape[1] - 2
    nxc = src_c.shape[0] - 2
    myc = src_c.shape[1] - 2
    diag = np.float32(2.0) * (np.float32(1.0) + k2)
    qtr = np.float32(0.25)
    two = np.float32(2.0)
    four = np.float32(4.0)
    for i in prange(1, nxf + 1):
        for j in range(1, myf + 1):
            r_buf[i, j] = (
                u_f[i + 1, j]
                + u_f[i - 1, j]
                + k2 * (u_f[i, j + 1] + u_f[i, j - 1])
                - diag * u_f[i, j]
                + src_f[i, j]
            )
    for I in prange(1, nxc + 1):
        fi = 2 * I
        for J in range(1, myc + 1):
            fj = 2 * J
            src_c[I, J] = qtr * (
                four * r_buf[fi, fj]
                + two * (r_buf[fi - 1, fj] + r_buf[fi + 1, fj] + r_buf[fi, fj - 1] + r_buf[fi, fj + 1])
                + (r_buf[fi - 1, fj - 1] + r_buf[fi - 1, fj + 1] + r_buf[fi + 1, fj - 1] + r_buf[fi + 1, fj + 1])
            )


@njit(**_NJIT_SER)
def _restrict_fw_ser_f32(u_f, src_f, k2, src_c, r_buf):
    nxf = u_f.shape[0] - 2
    myf = u_f.shape[1] - 2
    nxc = src_c.shape[0] - 2
    myc = src_c.shape[1] - 2
    diag = np.float32(2.0) * (np.float32(1.0) + k2)
    qtr = np.float32(0.25)
    two = np.float32(2.0)
    four = np.float32(4.0)
    for i in range(1, nxf + 1):
        for j in range(1, myf + 1):
            r_buf[i, j] = (
                u_f[i + 1, j]
                + u_f[i - 1, j]
                + k2 * (u_f[i, j + 1] + u_f[i, j - 1])
                - diag * u_f[i, j]
                + src_f[i, j]
            )
    for I in range(1, nxc + 1):
        fi = 2 * I
        for J in range(1, myc + 1):
            fj = 2 * J
            src_c[I, J] = qtr * (
                four * r_buf[fi, fj]
                + two * (r_buf[fi - 1, fj] + r_buf[fi + 1, fj] + r_buf[fi, fj - 1] + r_buf[fi, fj + 1])
                + (r_buf[fi - 1, fj - 1] + r_buf[fi - 1, fj + 1] + r_buf[fi + 1, fj - 1] + r_buf[fi + 1, fj + 1])
            )


@njit(**_NJIT_PAR)
def _prolong_add_par_f32(u_f, u_c):
    nxc = u_c.shape[0] - 2
    myc = u_c.shape[1] - 2
    half = np.float32(0.5)
    qtr = np.float32(0.25)
    for I in prange(0, nxc + 1):
        fi = 2 * I
        if I > 0:
            for J in range(1, myc + 1):
                fj = 2 * J
                u_f[fi, fj] += u_c[I, J]
            for J in range(0, myc + 1):
                fj = 2 * J
                u_f[fi, fj + 1] += half * (u_c[I, J] + u_c[I, J + 1])
        for J in range(1, myc + 1):
            fj = 2 * J
            u_f[fi + 1, fj] += half * (u_c[I, J] + u_c[I + 1, J])
        for J in range(0, myc + 1):
            fj = 2 * J
            u_f[fi + 1, fj + 1] += qtr * (u_c[I, J] + u_c[I + 1, J] + u_c[I, J + 1] + u_c[I + 1, J + 1])


@njit(**_NJIT_SER)
def _prolong_add_ser_f32(u_f, u_c):
    nxc = u_c.shape[0] - 2
    myc = u_c.shape[1] - 2
    half = np.float32(0.5)
    qtr = np.float32(0.25)
    for I in range(0, nxc + 1):
        fi = 2 * I
        if I > 0:
            for J in range(1, myc + 1):
                fj = 2 * J
                u_f[fi, fj] += u_c[I, J]
            for J in range(0, myc + 1):
                fj = 2 * J
                u_f[fi, fj + 1] += half * (u_c[I, J] + u_c[I, J + 1])
        for J in range(1, myc + 1):
            fj = 2 * J
            u_f[fi + 1, fj] += half * (u_c[I, J] + u_c[I + 1, J])
        for J in range(0, myc + 1):
            fj = 2 * J
            u_f[fi + 1, fj + 1] += qtr * (u_c[I, J] + u_c[I + 1, J] + u_c[I, J + 1] + u_c[I + 1, J + 1])


@njit(**_NJIT_SER)
def _mg_vcycle_f64(
    u0,
    src0,
    r0,
    u_pool,
    src_pool,
    r_pool,
    inv_d_pool,
    g_pool,
    z_all,
    z4,
    nxs,
    mys,
    u_offs,
    th_offs,
    n_levels,
    kappa2,
    omega_coarse,
    coarse_sweeps,
):
    for lvl in range(n_levels - 1):
        nx_f = nxs[lvl]
        my_f = mys[lvl]
        th0 = th_offs[lvl]
        inv_d_f = inv_d_pool[th0 : th0 + my_f]
        g_f = g_pool[th0 : th0 + my_f]

        nx_c = nxs[lvl + 1]
        my_c = mys[lvl + 1]
        off_c = u_offs[lvl + 1]
        sz_c = (nx_c + 2) * (my_c + 2)
        u_c = u_pool[off_c : off_c + sz_c].reshape((nx_c + 2, my_c + 2))
        src_c = src_pool[off_c : off_c + sz_c].reshape((nx_c + 2, my_c + 2))

        if lvl == 0:
            _yline_rb_sweep_par_f64(u0, src0, kappa2, inv_d_f, g_f, z_all, 1.0, False, 1)
            _restrict_fw_par_f64(u0, src0, kappa2, src_c, r0)
        else:
            off_f = u_offs[lvl]
            sz_f = (nx_f + 2) * (my_f + 2)
            u_f = u_pool[off_f : off_f + sz_f].reshape((nx_f + 2, my_f + 2))
            src_f = src_pool[off_f : off_f + sz_f].reshape((nx_f + 2, my_f + 2))
            r_f = r_pool[off_f : off_f + sz_f].reshape((nx_f + 2, my_f + 2))
            if nx_f >= 96:
                _yline_rb_sweep_par_f64(u_f, src_f, kappa2, inv_d_f, g_f, z_all, 1.0, True, 1)
                _restrict_fw_par_f64(u_f, src_f, kappa2, src_c, r_f)
            else:
                _yline_rb_sweep_ser_f64(u_f, src_f, kappa2, inv_d_f, g_f, z4, 1.0, True, 1)
                _restrict_fw_ser_f64(u_f, src_f, kappa2, src_c, r_f)

        for i in range(1, nx_c + 1):
            for j in range(1, my_c + 1):
                u_c[i, j] = 0.0

    lc = n_levels - 1
    nxc = nxs[lc]
    myc = mys[lc]
    thc = th_offs[lc]
    inv_d_c = inv_d_pool[thc : thc + myc]
    g_c = g_pool[thc : thc + myc]
    if lc == 0:
        _yline_rb_sweep_ser_f64(u0, src0, kappa2, inv_d_c, g_c, z4, omega_coarse, False, coarse_sweeps)
        return

    off_c = u_offs[lc]
    sz_c = (nxc + 2) * (myc + 2)
    u_coarse = u_pool[off_c : off_c + sz_c].reshape((nxc + 2, myc + 2))
    src_coarse = src_pool[off_c : off_c + sz_c].reshape((nxc + 2, myc + 2))
    _yline_rb_sweep_ser_f64(u_coarse, src_coarse, kappa2, inv_d_c, g_c, z4, omega_coarse, True, coarse_sweeps)

    for lvl in range(n_levels - 2, -1, -1):
        nx_f = nxs[lvl]
        my_f = mys[lvl]
        th0 = th_offs[lvl]
        inv_d_f = inv_d_pool[th0 : th0 + my_f]
        g_f = g_pool[th0 : th0 + my_f]

        nx_c = nxs[lvl + 1]
        my_c = mys[lvl + 1]
        off_c = u_offs[lvl + 1]
        sz_c = (nx_c + 2) * (my_c + 2)
        u_c = u_pool[off_c : off_c + sz_c].reshape((nx_c + 2, my_c + 2))

        if lvl == 0:
            _prolong_add_par_f64(u0, u_c)
            _yline_rb_sweep_par_f64(u0, src0, kappa2, inv_d_f, g_f, z_all, 1.0, False, 1)
        else:
            off_f = u_offs[lvl]
            sz_f = (nx_f + 2) * (my_f + 2)
            u_f = u_pool[off_f : off_f + sz_f].reshape((nx_f + 2, my_f + 2))
            src_f = src_pool[off_f : off_f + sz_f].reshape((nx_f + 2, my_f + 2))
            if nx_f >= 96:
                _prolong_add_par_f64(u_f, u_c)
                _yline_rb_sweep_par_f64(u_f, src_f, kappa2, inv_d_f, g_f, z_all, 1.0, True, 1)
            else:
                _prolong_add_ser_f64(u_f, u_c)
                _yline_rb_sweep_ser_f64(u_f, src_f, kappa2, inv_d_f, g_f, z4, 1.0, True, 1)


@njit(**_NJIT_SER)
def _mg_vcycle_f32(
    u0,
    src0,
    r0,
    u_pool,
    src_pool,
    r_pool,
    inv_d_pool,
    g_pool,
    z_all,
    z4,
    nxs,
    mys,
    u_offs,
    th_offs,
    n_levels,
    k2_32,
    om_c32,
    coarse_sweeps,
):
    one32 = np.float32(1.0)
    zero32 = np.float32(0.0)
    for lvl in range(n_levels - 1):
        nx_f = nxs[lvl]
        my_f = mys[lvl]
        th0 = th_offs[lvl]
        inv_d_f = inv_d_pool[th0 : th0 + my_f]
        g_f = g_pool[th0 : th0 + my_f]

        nx_c = nxs[lvl + 1]
        my_c = mys[lvl + 1]
        off_c = u_offs[lvl + 1]
        sz_c = (nx_c + 2) * (my_c + 2)
        u_c = u_pool[off_c : off_c + sz_c].reshape((nx_c + 2, my_c + 2))
        src_c = src_pool[off_c : off_c + sz_c].reshape((nx_c + 2, my_c + 2))

        if lvl == 0:
            _yline_rb_sweep_par_f32(u0, src0, k2_32, inv_d_f, g_f, z_all, one32, 1)
            _restrict_fw_par_f32(u0, src0, k2_32, src_c, r0)
        else:
            off_f = u_offs[lvl]
            sz_f = (nx_f + 2) * (my_f + 2)
            u_f = u_pool[off_f : off_f + sz_f].reshape((nx_f + 2, my_f + 2))
            src_f = src_pool[off_f : off_f + sz_f].reshape((nx_f + 2, my_f + 2))
            r_f = r_pool[off_f : off_f + sz_f].reshape((nx_f + 2, my_f + 2))
            if nx_f >= 96:
                _yline_rb_sweep_par_f32(u_f, src_f, k2_32, inv_d_f, g_f, z_all, one32, 1)
                _restrict_fw_par_f32(u_f, src_f, k2_32, src_c, r_f)
            else:
                _yline_rb_sweep_ser_f32(u_f, src_f, k2_32, inv_d_f, g_f, z4, one32, 1)
                _restrict_fw_ser_f32(u_f, src_f, k2_32, src_c, r_f)

        for i in range(1, nx_c + 1):
            for j in range(1, my_c + 1):
                u_c[i, j] = zero32

    lc = n_levels - 1
    nxc = nxs[lc]
    myc = mys[lc]
    thc = th_offs[lc]
    inv_d_c = inv_d_pool[thc : thc + myc]
    g_c = g_pool[thc : thc + myc]
    if lc == 0:
        _yline_rb_sweep_ser_f32(u0, src0, k2_32, inv_d_c, g_c, z4, om_c32, coarse_sweeps)
        return

    off_c = u_offs[lc]
    sz_c = (nxc + 2) * (myc + 2)
    u_coarse = u_pool[off_c : off_c + sz_c].reshape((nxc + 2, myc + 2))
    src_coarse = src_pool[off_c : off_c + sz_c].reshape((nxc + 2, myc + 2))
    _yline_rb_sweep_ser_f32(u_coarse, src_coarse, k2_32, inv_d_c, g_c, z4, om_c32, coarse_sweeps)

    for lvl in range(n_levels - 2, -1, -1):
        nx_f = nxs[lvl]
        my_f = mys[lvl]
        th0 = th_offs[lvl]
        inv_d_f = inv_d_pool[th0 : th0 + my_f]
        g_f = g_pool[th0 : th0 + my_f]

        nx_c = nxs[lvl + 1]
        my_c = mys[lvl + 1]
        off_c = u_offs[lvl + 1]
        sz_c = (nx_c + 2) * (my_c + 2)
        u_c = u_pool[off_c : off_c + sz_c].reshape((nx_c + 2, my_c + 2))

        if lvl == 0:
            _prolong_add_par_f32(u0, u_c)
            _yline_rb_sweep_par_f32(u0, src0, k2_32, inv_d_f, g_f, z_all, one32, 1)
        else:
            off_f = u_offs[lvl]
            sz_f = (nx_f + 2) * (my_f + 2)
            u_f = u_pool[off_f : off_f + sz_f].reshape((nx_f + 2, my_f + 2))
            src_f = src_pool[off_f : off_f + sz_f].reshape((nx_f + 2, my_f + 2))
            if nx_f >= 96:
                _prolong_add_par_f32(u_f, u_c)
                _yline_rb_sweep_par_f32(u_f, src_f, k2_32, inv_d_f, g_f, z_all, one32, 1)
            else:
                _prolong_add_ser_f32(u_f, u_c)
                _yline_rb_sweep_ser_f32(u_f, src_f, k2_32, inv_d_f, g_f, z4, one32, 1)


@njit(**_NJIT_SER)
def _solve_mg_f64(
    psi,
    src0,
    r0,
    omega,
    dxx_dm2,
    u_pool,
    src_pool,
    r_pool,
    inv_d_pool,
    g_pool,
    z_all,
    z4,
    nxs,
    mys,
    u_offs,
    th_offs,
    n_levels,
    kappa2,
    omega_coarse,
    coarse_sweeps,
    tol,
    max_cycles,
    nx,
    my,
):
    _compute_src_f64(src0, omega, dxx_dm2, nx, my)
    if _residual_exceeds_f64(psi, src0, kappa2, tol, nx, my) == 0:
        return 0

    count = 0
    while True:
        if count >= max_cycles:
            raise RuntimeError("mg f64 did not converge")
        _mg_vcycle_f64(
            psi,
            src0,
            r0,
            u_pool,
            src_pool,
            r_pool,
            inv_d_pool,
            g_pool,
            z_all,
            z4,
            nxs,
            mys,
            u_offs,
            th_offs,
            n_levels,
            kappa2,
            omega_coarse,
            coarse_sweeps,
        )
        count += 1
        if _residual_exceeds_f64(psi, src0, kappa2, tol, nx, my) == 0:
            break
    return count


@njit(**_NJIT_SER)
def _solve_mg_f32(
    psi,
    d32,
    src0_32,
    r0_32,
    omega,
    dxx_dm2,
    u_pool32,
    src_pool32,
    r_pool32,
    inv_d_pool32,
    g_pool32,
    z_all32,
    z4_32,
    nxs,
    mys,
    u_offs,
    th_offs,
    n_levels,
    kappa2,
    omega_coarse,
    coarse_sweeps,
    tol,
    max_cycles,
    nx,
    my,
):
    k2_32 = np.float32(kappa2)
    tol32 = np.float32(tol)
    if _compute_residual_to_padded_f32(psi, omega, dxx_dm2, kappa2, src0_32, tol32, nx, my) == 0:
        return 0

    _zero_interior_f32(d32, nx, my)
    om_c32 = np.float32(omega_coarse)
    count = 0
    prev_res = 1.0e30
    while True:
        if count >= max_cycles:
            raise RuntimeError("mg f32 did not converge")
        _mg_vcycle_f32(
            d32,
            src0_32,
            r0_32,
            u_pool32,
            src_pool32,
            r_pool32,
            inv_d_pool32,
            g_pool32,
            z_all32,
            z4_32,
            nxs,
            mys,
            u_offs,
            th_offs,
            n_levels,
            k2_32,
            om_c32,
            coarse_sweeps,
        )
        count += 1
        if _residual_exceeds_f32(d32, src0_32, k2_32, tol32, nx, my) == 0:
            break
        if count >= 5:
            cur_res = _residual_inf_f32(d32, src0_32, k2_32, nx, my)
            if cur_res >= 0.99 * prev_res:
                break
            prev_res = cur_res

    _accumulate_padded_f32(psi, d32, nx, my)
    return count


# =============================================================================
# Solver 5: Hockney Fourier-Tridiagonal Direct Solver (dst_thomas)
# =============================================================================


@njit(**_NJIT_PAR)
def _thomas_x_tiled_f64(buf, g, nx, my):
    """Parallel L1-tiled unit-stride SIMD Thomas solve along axis 0 (x) across all my modes."""
    tile = 64
    n_tiles = (my + tile - 1) // tile
    for t in prange(n_tiles):
        l0 = t * tile
        l1 = l0 + tile
        if l1 > my:
            l1 = my
        for l in range(l0, l1):
            buf[0, l] = g[0, l] * buf[0, l]
        for i in range(1, nx):
            for l in range(l0, l1):
                buf[i, l] = g[i, l] * (buf[i, l] + buf[i - 1, l])
        for i in range(nx - 2, -1, -1):
            for l in range(l0, l1):
                buf[i, l] = buf[i, l] + g[i, l] * buf[i + 1, l]


@njit(**_NJIT_PAR)
def _thomas_x_tiled_f32(buf, g, nx, my):
    """Parallel L1-tiled unit-stride SIMD Thomas solve in float32 along axis 0 (x)."""
    tile = 64
    n_tiles = (my + tile - 1) // tile
    for t in prange(n_tiles):
        l0 = t * tile
        l1 = l0 + tile
        if l1 > my:
            l1 = my
        for l in range(l0, l1):
            buf[0, l] = g[0, l] * buf[0, l]
        for i in range(1, nx):
            for l in range(l0, l1):
                buf[i, l] = g[i, l] * (buf[i, l] + buf[i - 1, l])
        for i in range(nx - 2, -1, -1):
            for l in range(l0, l1):
                buf[i, l] = buf[i, l] + g[i, l] * buf[i + 1, l]


@njit(**_NJIT_PAR)
def _fill_packed_rhs_f64(buf, psi, omega, dxx_dm2, kappa2, scale, nx, my):
    for i in prange(1, nx + 1):
        im1 = i - 1
        for j in range(1, my + 1):
            buf[im1, j - 1] = omega[i, j] * dxx_dm2[i, j] * scale
    k2s = kappa2 * scale
    for j in range(1, my + 1):
        jm1 = j - 1
        buf[0, jm1] += psi[0, j] * scale
        buf[nx - 1, jm1] += psi[nx + 1, j] * scale
    for i in range(1, nx + 1):
        im1 = i - 1
        buf[im1, 0] += psi[i, 0] * k2s
        buf[im1, my - 1] += psi[i, my + 1] * k2s


@njit(**_NJIT_PAR)
def _copy_packed_to_psi_f64(psi, buf, nx, my):
    for i in prange(1, nx + 1):
        im1 = i - 1
        for j in range(1, my + 1):
            psi[i, j] = buf[im1, j - 1]


@njit(**_NJIT_SER)
def _solve_dst_thomas_fftw_f64(psi, omega, dxx_dm2, kappa2, buf64, g64, plan_ptr, nx, my):
    inv_2myp1 = 1.0 / (2.0 * (my + 1))
    _fill_packed_rhs_f64(buf64, psi, omega, dxx_dm2, kappa2, inv_2myp1, nx, my)
    ptr = buf64.ctypes.data
    CFUNC_EXEC64(plan_ptr, ptr, ptr)
    _thomas_x_tiled_f64(buf64, g64, nx, my)
    CFUNC_EXEC64(plan_ptr, ptr, ptr)
    _copy_packed_to_psi_f64(psi, buf64, nx, my)
    return 1


@njit(**_NJIT_SER)
def _solve_dst_thomas_fftw_f32(psi, omega, dxx_dm2, kappa2, buf32, g32, plan_ptr, nx, my):
    inv_2myp1 = 1.0 / (2.0 * (my + 1))
    _compute_residual_to_packed_f32(psi, omega, dxx_dm2, kappa2, buf32, inv_2myp1, nx, my)
    ptr = buf32.ctypes.data
    CFUNC_EXEC32(plan_ptr, ptr, ptr)
    _thomas_x_tiled_f32(buf32, g32, nx, my)
    CFUNC_EXEC32(plan_ptr, ptr, ptr)
    _accumulate_packed_f32(psi, buf32, nx, my)
    return 1


# =============================================================================
# Solver 6: 2D Spectral Fast Poisson Direct Solver (dst2d)
# =============================================================================


@njit(**_NJIT_PAR)
def _mul_spectral_f64(buf, inv_denom, nx, my):
    for i in prange(nx):
        for j in range(my):
            buf[i, j] *= inv_denom[i, j]


@njit(**_NJIT_PAR)
def _mul_spectral_f32(buf, inv_denom, nx, my):
    for i in prange(nx):
        for j in range(my):
            buf[i, j] *= inv_denom[i, j]


@njit(**_NJIT_SER)
def _solve_dst2d_fftw_f64(psi, omega, dxx_dm2, kappa2, buf64, pos_inv_denom64, plan_ptr, nx, my):
    _fill_packed_rhs_f64(buf64, psi, omega, dxx_dm2, kappa2, 1.0, nx, my)
    ptr = buf64.ctypes.data
    CFUNC_EXEC64(plan_ptr, ptr, ptr)
    _mul_spectral_f64(buf64, pos_inv_denom64, nx, my)
    CFUNC_EXEC64(plan_ptr, ptr, ptr)
    _copy_packed_to_psi_f64(psi, buf64, nx, my)
    return 1


@njit(**_NJIT_SER)
def _solve_dst2d_fftw_f32(psi, omega, dxx_dm2, kappa2, buf32, pos_inv_denom32, plan_ptr, nx, my):
    _compute_residual_to_packed_f32(psi, omega, dxx_dm2, kappa2, buf32, 1.0, nx, my)
    ptr = buf32.ctypes.data
    CFUNC_EXEC32(plan_ptr, ptr, ptr)
    _mul_spectral_f32(buf32, pos_inv_denom32, nx, my)
    CFUNC_EXEC32(plan_ptr, ptr, ptr)
    _accumulate_packed_f32(psi, buf32, nx, my)
    return 1


# =============================================================================
# Shared per-step pre/post helpers + focused per-(solver, mixed) @njit drivers
# (Compiling only the active solver cuts JIT warmup ~5x!)
# =============================================================================


@njit(**_NJIT_SER)
def _advance_omega_and_extrap(
    flux,
    extrap,
    local_step,
    om_nxt,
    om_cur,
    psi,
    psi_prev,
    u,
    v,
    uhat,
    vhat,
    dm,
    c_center,
    inv_dm2,
    cx2,
    cy2,
    alpha_x,
    alpha_y,
    nx,
    my,
):
    if flux == 0:
        _omega_step_std(om_nxt, om_cur, u, v, dm, c_center, inv_dm2, cx2, cy2, alpha_x, alpha_y, nx, my)
    else:
        _omega_step_flux(om_nxt, om_cur, uhat, vhat, c_center, inv_dm2, cx2, cy2, alpha_x, alpha_y, nx, my)
    if extrap == 1:
        _extrapolate_psi(psi, psi_prev, local_step, nx, my)


@njit(**_NJIT_SER)
def _apply_boundaries_and_uv(
    flux,
    om_nxt,
    psi,
    u,
    v,
    uhat,
    vhat,
    v_wall,
    dm_wall,
    nx,
    my,
    timestep,
    dt,
    boundary_layers,
    ia,
    ib,
    jet_amplitude,
    jet_frequency,
    jet_psi_coeff,
    wall_sqrt_x2p1,
    inv_2dyy_dm2_wall,
    inv_dx2_dm2_wall,
    psi_top,
    u_top,
    v_top,
    uhat_top,
    vhat_top,
    psi_left,
    psi_right,
    u_left,
    u_right,
    v_left,
    v_right,
    uhat_left,
    uhat_right,
    vhat_left,
    vhat_right,
    side_dm_ratio_left,
    side_dm_ratio_right,
    inv_dy2_dm,
    inv_dx2_dm,
    inv_dy2,
    inv_dx2,
):
    if flux == 0:
        _boundaries_walls_std(
            om_nxt,
            psi,
            u,
            v,
            nx,
            my,
            timestep,
            dt,
            boundary_layers,
            ia,
            ib,
            jet_amplitude,
            jet_frequency,
            jet_psi_coeff,
            wall_sqrt_x2p1,
            inv_2dyy_dm2_wall,
            inv_dx2_dm2_wall,
            psi_top,
            u_top,
            v_top,
            psi_left,
            psi_right,
            u_left,
            u_right,
            v_left,
            v_right,
        )
        _interior_uv_std(psi, u, v, inv_dy2_dm, inv_dx2_dm, nx, my)
    else:
        _boundaries_walls_flux(
            om_nxt,
            psi,
            uhat,
            vhat,
            v_wall,
            dm_wall,
            nx,
            my,
            timestep,
            dt,
            boundary_layers,
            ia,
            ib,
            jet_amplitude,
            jet_frequency,
            jet_psi_coeff,
            wall_sqrt_x2p1,
            inv_2dyy_dm2_wall,
            inv_dx2_dm2_wall,
            psi_top,
            uhat_top,
            vhat_top,
            psi_left,
            psi_right,
            uhat_left,
            uhat_right,
            vhat_left,
            vhat_right,
            side_dm_ratio_left,
            side_dm_ratio_right,
        )
        _interior_uv_flux(psi, uhat, vhat, inv_dy2, inv_dx2, nx, my)


@njit(**_NJIT_SER)
def _driver_jacobi_f64(
    extrap, flux, steps, start_timestep, nx, my, dt, tol, max_iter, boundary_layers,
    ia, ib, jet_amp, jet_freq, kappa2, kappa_a, cx2, cy2, alpha_x, alpha_y, inv_dy2, inv_dx2,
    omega, psi, u, v, dm, inv_dm, inv_dm2, c_center, dxx_dm2, inv_dy2_dm, inv_dx2_dm,
    jet_psi_coeff, wall_sqrt_x2p1, dm_wall, inv_2dyy_dm2_wall, inv_dx2_dm2_wall,
    psi_top, u_top, v_top, uhat_top, vhat_top,
    psi_left, psi_right, u_left, u_right, v_left, v_right,
    uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
    omega_buf, psi_prev, uhat, vhat, v_wall,
    psi_buf, src64,
):
    if flux == 1:
        _flux_init(u, v, dm, uhat, vhat, v_wall)
    om_cur, om_nxt = omega, omega_buf
    total_iters = 0
    final_res = 0.0
    for local_step in range(1, steps + 1):
        _advance_omega_and_extrap(
            flux, extrap, local_step, om_nxt, om_cur, psi, psi_prev, u, v, uhat, vhat,
            dm, c_center, inv_dm2, cx2, cy2, alpha_x, alpha_y, nx, my,
        )
        total_iters += _solve_jacobi_f64(psi, psi_buf, src64, om_nxt, dxx_dm2, kappa_a, kappa2, tol, max_iter, nx, my)
        if local_step == steps:
            final_res = _exact_residual_inf_f64(psi, om_nxt, dxx_dm2, kappa2, nx, my)
        _apply_boundaries_and_uv(
            flux, om_nxt, psi, u, v, uhat, vhat, v_wall, dm_wall, nx, my, start_timestep + local_step, dt,
            boundary_layers, ia, ib, jet_amp, jet_freq, jet_psi_coeff, wall_sqrt_x2p1,
            inv_2dyy_dm2_wall, inv_dx2_dm2_wall, psi_top, u_top, v_top, uhat_top, vhat_top,
            psi_left, psi_right, u_left, u_right, v_left, v_right,
            uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
            inv_dy2_dm, inv_dx2_dm, inv_dy2, inv_dx2,
        )
        om_cur, om_nxt = om_nxt, om_cur
    if (steps & 1) == 1:
        _copy_full_f64(omega, om_cur, nx + 2, my + 2)
    if flux == 1:
        _flux_reconstruct(u, v, inv_dm, uhat, vhat, v_wall)
    return total_iters, final_res


@njit(**_NJIT_SER)
def _driver_jacobi_f32(
    extrap, flux, steps, start_timestep, nx, my, dt, tol, max_iter, boundary_layers,
    ia, ib, jet_amp, jet_freq, kappa2, kappa_a, cx2, cy2, alpha_x, alpha_y, inv_dy2, inv_dx2,
    omega, psi, u, v, dm, inv_dm, inv_dm2, c_center, dxx_dm2, inv_dy2_dm, inv_dx2_dm,
    jet_psi_coeff, wall_sqrt_x2p1, dm_wall, inv_2dyy_dm2_wall, inv_dx2_dm2_wall,
    psi_top, u_top, v_top, uhat_top, vhat_top,
    psi_left, psi_right, u_left, u_right, v_left, v_right,
    uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
    omega_buf, psi_prev, uhat, vhat, v_wall,
    d32_a, d32_b, src32,
):
    if flux == 1:
        _flux_init(u, v, dm, uhat, vhat, v_wall)
    om_cur, om_nxt = omega, omega_buf
    total_iters = 0
    final_res = 0.0
    for local_step in range(1, steps + 1):
        _advance_omega_and_extrap(
            flux, extrap, local_step, om_nxt, om_cur, psi, psi_prev, u, v, uhat, vhat,
            dm, c_center, inv_dm2, cx2, cy2, alpha_x, alpha_y, nx, my,
        )
        total_iters += _solve_jacobi_f32(psi, d32_a, d32_b, src32, om_nxt, dxx_dm2, kappa_a, kappa2, tol, max_iter, nx, my)
        if local_step == steps:
            final_res = _exact_residual_inf_f64(psi, om_nxt, dxx_dm2, kappa2, nx, my)
        _apply_boundaries_and_uv(
            flux, om_nxt, psi, u, v, uhat, vhat, v_wall, dm_wall, nx, my, start_timestep + local_step, dt,
            boundary_layers, ia, ib, jet_amp, jet_freq, jet_psi_coeff, wall_sqrt_x2p1,
            inv_2dyy_dm2_wall, inv_dx2_dm2_wall, psi_top, u_top, v_top, uhat_top, vhat_top,
            psi_left, psi_right, u_left, u_right, v_left, v_right,
            uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
            inv_dy2_dm, inv_dx2_dm, inv_dy2, inv_dx2,
        )
        om_cur, om_nxt = om_nxt, om_cur
    if (steps & 1) == 1:
        _copy_full_f64(omega, om_cur, nx + 2, my + 2)
    if flux == 1:
        _flux_reconstruct(u, v, inv_dm, uhat, vhat, v_wall)
    return total_iters, final_res


@njit(**_NJIT_SER)
def _driver_rbsor_f64(
    extrap, flux, steps, start_timestep, nx, my, dt, tol, max_iter, boundary_layers,
    ia, ib, jet_amp, jet_freq, kappa2, kappa_a, cx2, cy2, alpha_x, alpha_y, inv_dy2, inv_dx2,
    omega, psi, u, v, dm, inv_dm, inv_dm2, c_center, dxx_dm2, inv_dy2_dm, inv_dx2_dm,
    jet_psi_coeff, wall_sqrt_x2p1, dm_wall, inv_2dyy_dm2_wall, inv_dx2_dm2_wall,
    psi_top, u_top, v_top, uhat_top, vhat_top,
    psi_left, psi_right, u_left, u_right, v_left, v_right,
    uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
    omega_buf, psi_prev, uhat, vhat, v_wall,
    src64, omega_sor,
):
    if flux == 1:
        _flux_init(u, v, dm, uhat, vhat, v_wall)
    om_cur, om_nxt = omega, omega_buf
    total_iters = 0
    final_res = 0.0
    for local_step in range(1, steps + 1):
        _advance_omega_and_extrap(
            flux, extrap, local_step, om_nxt, om_cur, psi, psi_prev, u, v, uhat, vhat,
            dm, c_center, inv_dm2, cx2, cy2, alpha_x, alpha_y, nx, my,
        )
        total_iters += _solve_rbsor_f64(psi, src64, om_nxt, dxx_dm2, kappa_a, kappa2, omega_sor, tol, max_iter, nx, my)
        if local_step == steps:
            final_res = _exact_residual_inf_f64(psi, om_nxt, dxx_dm2, kappa2, nx, my)
        _apply_boundaries_and_uv(
            flux, om_nxt, psi, u, v, uhat, vhat, v_wall, dm_wall, nx, my, start_timestep + local_step, dt,
            boundary_layers, ia, ib, jet_amp, jet_freq, jet_psi_coeff, wall_sqrt_x2p1,
            inv_2dyy_dm2_wall, inv_dx2_dm2_wall, psi_top, u_top, v_top, uhat_top, vhat_top,
            psi_left, psi_right, u_left, u_right, v_left, v_right,
            uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
            inv_dy2_dm, inv_dx2_dm, inv_dy2, inv_dx2,
        )
        om_cur, om_nxt = om_nxt, om_cur
    if (steps & 1) == 1:
        _copy_full_f64(omega, om_cur, nx + 2, my + 2)
    if flux == 1:
        _flux_reconstruct(u, v, inv_dm, uhat, vhat, v_wall)
    return total_iters, final_res


@njit(**_NJIT_SER)
def _driver_rbsor_f32(
    extrap, flux, steps, start_timestep, nx, my, dt, tol, max_iter, boundary_layers,
    ia, ib, jet_amp, jet_freq, kappa2, kappa_a, cx2, cy2, alpha_x, alpha_y, inv_dy2, inv_dx2,
    omega, psi, u, v, dm, inv_dm, inv_dm2, c_center, dxx_dm2, inv_dy2_dm, inv_dx2_dm,
    jet_psi_coeff, wall_sqrt_x2p1, dm_wall, inv_2dyy_dm2_wall, inv_dx2_dm2_wall,
    psi_top, u_top, v_top, uhat_top, vhat_top,
    psi_left, psi_right, u_left, u_right, v_left, v_right,
    uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
    omega_buf, psi_prev, uhat, vhat, v_wall,
    d32_a, src32, omega_sor,
):
    if flux == 1:
        _flux_init(u, v, dm, uhat, vhat, v_wall)
    om_cur, om_nxt = omega, omega_buf
    total_iters = 0
    final_res = 0.0
    for local_step in range(1, steps + 1):
        _advance_omega_and_extrap(
            flux, extrap, local_step, om_nxt, om_cur, psi, psi_prev, u, v, uhat, vhat,
            dm, c_center, inv_dm2, cx2, cy2, alpha_x, alpha_y, nx, my,
        )
        total_iters += _solve_rbsor_f32(psi, d32_a, src32, om_nxt, dxx_dm2, kappa_a, kappa2, omega_sor, tol, max_iter, nx, my)
        if local_step == steps:
            final_res = _exact_residual_inf_f64(psi, om_nxt, dxx_dm2, kappa2, nx, my)
        _apply_boundaries_and_uv(
            flux, om_nxt, psi, u, v, uhat, vhat, v_wall, dm_wall, nx, my, start_timestep + local_step, dt,
            boundary_layers, ia, ib, jet_amp, jet_freq, jet_psi_coeff, wall_sqrt_x2p1,
            inv_2dyy_dm2_wall, inv_dx2_dm2_wall, psi_top, u_top, v_top, uhat_top, vhat_top,
            psi_left, psi_right, u_left, u_right, v_left, v_right,
            uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
            inv_dy2_dm, inv_dx2_dm, inv_dy2, inv_dx2,
        )
        om_cur, om_nxt = om_nxt, om_cur
    if (steps & 1) == 1:
        _copy_full_f64(omega, om_cur, nx + 2, my + 2)
    if flux == 1:
        _flux_reconstruct(u, v, inv_dm, uhat, vhat, v_wall)
    return total_iters, final_res


@njit(**_NJIT_SER)
def _driver_linesor_f64(
    extrap, flux, steps, start_timestep, nx, my, dt, tol, max_iter, boundary_layers,
    ia, ib, jet_amp, jet_freq, kappa2, kappa_a, cx2, cy2, alpha_x, alpha_y, inv_dy2, inv_dx2,
    omega, psi, u, v, dm, inv_dm, inv_dm2, c_center, dxx_dm2, inv_dy2_dm, inv_dx2_dm,
    jet_psi_coeff, wall_sqrt_x2p1, dm_wall, inv_2dyy_dm2_wall, inv_dx2_dm2_wall,
    psi_top, u_top, v_top, uhat_top, vhat_top,
    psi_left, psi_right, u_left, u_right, v_left, v_right,
    uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
    omega_buf, psi_prev, uhat, vhat, v_wall,
    src64, inv_d_y64, g_y64, z_all64, omega_line,
):
    if flux == 1:
        _flux_init(u, v, dm, uhat, vhat, v_wall)
    om_cur, om_nxt = omega, omega_buf
    total_iters = 0
    final_res = 0.0
    for local_step in range(1, steps + 1):
        _advance_omega_and_extrap(
            flux, extrap, local_step, om_nxt, om_cur, psi, psi_prev, u, v, uhat, vhat,
            dm, c_center, inv_dm2, cx2, cy2, alpha_x, alpha_y, nx, my,
        )
        total_iters += _solve_linesor_f64(
            psi, src64, om_nxt, dxx_dm2, kappa2, inv_d_y64, g_y64, z_all64, omega_line, tol, max_iter, nx, my
        )
        if local_step == steps:
            final_res = _exact_residual_inf_f64(psi, om_nxt, dxx_dm2, kappa2, nx, my)
        _apply_boundaries_and_uv(
            flux, om_nxt, psi, u, v, uhat, vhat, v_wall, dm_wall, nx, my, start_timestep + local_step, dt,
            boundary_layers, ia, ib, jet_amp, jet_freq, jet_psi_coeff, wall_sqrt_x2p1,
            inv_2dyy_dm2_wall, inv_dx2_dm2_wall, psi_top, u_top, v_top, uhat_top, vhat_top,
            psi_left, psi_right, u_left, u_right, v_left, v_right,
            uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
            inv_dy2_dm, inv_dx2_dm, inv_dy2, inv_dx2,
        )
        om_cur, om_nxt = om_nxt, om_cur
    if (steps & 1) == 1:
        _copy_full_f64(omega, om_cur, nx + 2, my + 2)
    if flux == 1:
        _flux_reconstruct(u, v, inv_dm, uhat, vhat, v_wall)
    return total_iters, final_res


@njit(**_NJIT_SER)
def _driver_linesor_f32(
    extrap, flux, steps, start_timestep, nx, my, dt, tol, max_iter, boundary_layers,
    ia, ib, jet_amp, jet_freq, kappa2, kappa_a, cx2, cy2, alpha_x, alpha_y, inv_dy2, inv_dx2,
    omega, psi, u, v, dm, inv_dm, inv_dm2, c_center, dxx_dm2, inv_dy2_dm, inv_dx2_dm,
    jet_psi_coeff, wall_sqrt_x2p1, dm_wall, inv_2dyy_dm2_wall, inv_dx2_dm2_wall,
    psi_top, u_top, v_top, uhat_top, vhat_top,
    psi_left, psi_right, u_left, u_right, v_left, v_right,
    uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
    omega_buf, psi_prev, uhat, vhat, v_wall,
    d32_a, src32, inv_d_y32, g_y32, z_all32, omega_line,
):
    if flux == 1:
        _flux_init(u, v, dm, uhat, vhat, v_wall)
    om_cur, om_nxt = omega, omega_buf
    total_iters = 0
    final_res = 0.0
    for local_step in range(1, steps + 1):
        _advance_omega_and_extrap(
            flux, extrap, local_step, om_nxt, om_cur, psi, psi_prev, u, v, uhat, vhat,
            dm, c_center, inv_dm2, cx2, cy2, alpha_x, alpha_y, nx, my,
        )
        total_iters += _solve_linesor_f32(
            psi, d32_a, src32, om_nxt, dxx_dm2, kappa2, inv_d_y32, g_y32, z_all32, omega_line, tol, max_iter, nx, my
        )
        if local_step == steps:
            final_res = _exact_residual_inf_f64(psi, om_nxt, dxx_dm2, kappa2, nx, my)
        _apply_boundaries_and_uv(
            flux, om_nxt, psi, u, v, uhat, vhat, v_wall, dm_wall, nx, my, start_timestep + local_step, dt,
            boundary_layers, ia, ib, jet_amp, jet_freq, jet_psi_coeff, wall_sqrt_x2p1,
            inv_2dyy_dm2_wall, inv_dx2_dm2_wall, psi_top, u_top, v_top, uhat_top, vhat_top,
            psi_left, psi_right, u_left, u_right, v_left, v_right,
            uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
            inv_dy2_dm, inv_dx2_dm, inv_dy2, inv_dx2,
        )
        om_cur, om_nxt = om_nxt, om_cur
    if (steps & 1) == 1:
        _copy_full_f64(omega, om_cur, nx + 2, my + 2)
    if flux == 1:
        _flux_reconstruct(u, v, inv_dm, uhat, vhat, v_wall)
    return total_iters, final_res


@njit(**_NJIT_SER)
def _driver_mg_f64(
    extrap, flux, steps, start_timestep, nx, my, dt, tol, max_iter, boundary_layers,
    ia, ib, jet_amp, jet_freq, kappa2, kappa_a, cx2, cy2, alpha_x, alpha_y, inv_dy2, inv_dx2,
    omega, psi, u, v, dm, inv_dm, inv_dm2, c_center, dxx_dm2, inv_dy2_dm, inv_dx2_dm,
    jet_psi_coeff, wall_sqrt_x2p1, dm_wall, inv_2dyy_dm2_wall, inv_dx2_dm2_wall,
    psi_top, u_top, v_top, uhat_top, vhat_top,
    psi_left, psi_right, u_left, u_right, v_left, v_right,
    uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
    omega_buf, psi_prev, uhat, vhat, v_wall,
    src64, r0_64, mg_u64, mg_src64, mg_r64, mg_inv_d64, mg_g64, z_all64, z4_64,
    mg_nxs, mg_mys, mg_u_offs, mg_th_offs, mg_n_levels, omega_mg_coarse, mg_coarse_sweeps,
):
    if flux == 1:
        _flux_init(u, v, dm, uhat, vhat, v_wall)
    om_cur, om_nxt = omega, omega_buf
    total_iters = 0
    final_res = 0.0
    for local_step in range(1, steps + 1):
        _advance_omega_and_extrap(
            flux, extrap, local_step, om_nxt, om_cur, psi, psi_prev, u, v, uhat, vhat,
            dm, c_center, inv_dm2, cx2, cy2, alpha_x, alpha_y, nx, my,
        )
        total_iters += _solve_mg_f64(
            psi, src64, r0_64, om_nxt, dxx_dm2,
            mg_u64, mg_src64, mg_r64, mg_inv_d64, mg_g64, z_all64, z4_64,
            mg_nxs, mg_mys, mg_u_offs, mg_th_offs, mg_n_levels,
            kappa2, omega_mg_coarse, mg_coarse_sweeps, tol, 200, nx, my,
        )
        if local_step == steps:
            final_res = _exact_residual_inf_f64(psi, om_nxt, dxx_dm2, kappa2, nx, my)
        _apply_boundaries_and_uv(
            flux, om_nxt, psi, u, v, uhat, vhat, v_wall, dm_wall, nx, my, start_timestep + local_step, dt,
            boundary_layers, ia, ib, jet_amp, jet_freq, jet_psi_coeff, wall_sqrt_x2p1,
            inv_2dyy_dm2_wall, inv_dx2_dm2_wall, psi_top, u_top, v_top, uhat_top, vhat_top,
            psi_left, psi_right, u_left, u_right, v_left, v_right,
            uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
            inv_dy2_dm, inv_dx2_dm, inv_dy2, inv_dx2,
        )
        om_cur, om_nxt = om_nxt, om_cur
    if (steps & 1) == 1:
        _copy_full_f64(omega, om_cur, nx + 2, my + 2)
    if flux == 1:
        _flux_reconstruct(u, v, inv_dm, uhat, vhat, v_wall)
    return total_iters, final_res


@njit(**_NJIT_SER)
def _driver_mg_f32(
    extrap, flux, steps, start_timestep, nx, my, dt, tol, max_iter, boundary_layers,
    ia, ib, jet_amp, jet_freq, kappa2, kappa_a, cx2, cy2, alpha_x, alpha_y, inv_dy2, inv_dx2,
    omega, psi, u, v, dm, inv_dm, inv_dm2, c_center, dxx_dm2, inv_dy2_dm, inv_dx2_dm,
    jet_psi_coeff, wall_sqrt_x2p1, dm_wall, inv_2dyy_dm2_wall, inv_dx2_dm2_wall,
    psi_top, u_top, v_top, uhat_top, vhat_top,
    psi_left, psi_right, u_left, u_right, v_left, v_right,
    uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
    omega_buf, psi_prev, uhat, vhat, v_wall,
    d32_a, src32, r0_32, mg_u32, mg_src32, mg_r32, mg_inv_d32, mg_g32, z_all32, z4_32,
    mg_nxs, mg_mys, mg_u_offs, mg_th_offs, mg_n_levels, omega_mg_coarse, mg_coarse_sweeps,
):
    if flux == 1:
        _flux_init(u, v, dm, uhat, vhat, v_wall)
    om_cur, om_nxt = omega, omega_buf
    total_iters = 0
    final_res = 0.0
    for local_step in range(1, steps + 1):
        _advance_omega_and_extrap(
            flux, extrap, local_step, om_nxt, om_cur, psi, psi_prev, u, v, uhat, vhat,
            dm, c_center, inv_dm2, cx2, cy2, alpha_x, alpha_y, nx, my,
        )
        total_iters += _solve_mg_f32(
            psi, d32_a, src32, r0_32, om_nxt, dxx_dm2,
            mg_u32, mg_src32, mg_r32, mg_inv_d32, mg_g32, z_all32, z4_32,
            mg_nxs, mg_mys, mg_u_offs, mg_th_offs, mg_n_levels,
            kappa2, omega_mg_coarse, mg_coarse_sweeps, tol, 200, nx, my,
        )
        if local_step == steps:
            final_res = _exact_residual_inf_f64(psi, om_nxt, dxx_dm2, kappa2, nx, my)
        _apply_boundaries_and_uv(
            flux, om_nxt, psi, u, v, uhat, vhat, v_wall, dm_wall, nx, my, start_timestep + local_step, dt,
            boundary_layers, ia, ib, jet_amp, jet_freq, jet_psi_coeff, wall_sqrt_x2p1,
            inv_2dyy_dm2_wall, inv_dx2_dm2_wall, psi_top, u_top, v_top, uhat_top, vhat_top,
            psi_left, psi_right, u_left, u_right, v_left, v_right,
            uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
            inv_dy2_dm, inv_dx2_dm, inv_dy2, inv_dx2,
        )
        om_cur, om_nxt = om_nxt, om_cur
    if (steps & 1) == 1:
        _copy_full_f64(omega, om_cur, nx + 2, my + 2)
    if flux == 1:
        _flux_reconstruct(u, v, inv_dm, uhat, vhat, v_wall)
    return total_iters, final_res


@njit(**_NJIT_SER)
def _driver_dst_thomas_f64(
    extrap, flux, steps, start_timestep, nx, my, dt, tol, max_iter, boundary_layers,
    ia, ib, jet_amp, jet_freq, kappa2, kappa_a, cx2, cy2, alpha_x, alpha_y, inv_dy2, inv_dx2,
    omega, psi, u, v, dm, inv_dm, inv_dm2, c_center, dxx_dm2, inv_dy2_dm, inv_dx2_dm,
    jet_psi_coeff, wall_sqrt_x2p1, dm_wall, inv_2dyy_dm2_wall, inv_dx2_dm2_wall,
    psi_top, u_top, v_top, uhat_top, vhat_top,
    psi_left, psi_right, u_left, u_right, v_left, v_right,
    uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
    omega_buf, psi_prev, uhat, vhat, v_wall,
    buf_pack64, thomas_g64, fftw_plan_ptr,
):
    if flux == 1:
        _flux_init(u, v, dm, uhat, vhat, v_wall)
    om_cur, om_nxt = omega, omega_buf
    total_iters = 0
    final_res = 0.0
    for local_step in range(1, steps + 1):
        _advance_omega_and_extrap(
            flux, extrap, local_step, om_nxt, om_cur, psi, psi_prev, u, v, uhat, vhat,
            dm, c_center, inv_dm2, cx2, cy2, alpha_x, alpha_y, nx, my,
        )
        total_iters += _solve_dst_thomas_fftw_f64(
            psi, om_nxt, dxx_dm2, kappa2, buf_pack64, thomas_g64, fftw_plan_ptr, nx, my
        )
        if local_step == steps:
            final_res = _exact_residual_inf_f64(psi, om_nxt, dxx_dm2, kappa2, nx, my)
        _apply_boundaries_and_uv(
            flux, om_nxt, psi, u, v, uhat, vhat, v_wall, dm_wall, nx, my, start_timestep + local_step, dt,
            boundary_layers, ia, ib, jet_amp, jet_freq, jet_psi_coeff, wall_sqrt_x2p1,
            inv_2dyy_dm2_wall, inv_dx2_dm2_wall, psi_top, u_top, v_top, uhat_top, vhat_top,
            psi_left, psi_right, u_left, u_right, v_left, v_right,
            uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
            inv_dy2_dm, inv_dx2_dm, inv_dy2, inv_dx2,
        )
        om_cur, om_nxt = om_nxt, om_cur
    if (steps & 1) == 1:
        _copy_full_f64(omega, om_cur, nx + 2, my + 2)
    if flux == 1:
        _flux_reconstruct(u, v, inv_dm, uhat, vhat, v_wall)
    return total_iters, final_res


@njit(**_NJIT_SER)
def _driver_dst_thomas_f32(
    extrap, flux, steps, start_timestep, nx, my, dt, tol, max_iter, boundary_layers,
    ia, ib, jet_amp, jet_freq, kappa2, kappa_a, cx2, cy2, alpha_x, alpha_y, inv_dy2, inv_dx2,
    omega, psi, u, v, dm, inv_dm, inv_dm2, c_center, dxx_dm2, inv_dy2_dm, inv_dx2_dm,
    jet_psi_coeff, wall_sqrt_x2p1, dm_wall, inv_2dyy_dm2_wall, inv_dx2_dm2_wall,
    psi_top, u_top, v_top, uhat_top, vhat_top,
    psi_left, psi_right, u_left, u_right, v_left, v_right,
    uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
    omega_buf, psi_prev, uhat, vhat, v_wall,
    buf_pack32, thomas_g32, fftw_plan_ptr,
):
    if flux == 1:
        _flux_init(u, v, dm, uhat, vhat, v_wall)
    om_cur, om_nxt = omega, omega_buf
    total_iters = 0
    final_res = 0.0
    for local_step in range(1, steps + 1):
        _advance_omega_and_extrap(
            flux, extrap, local_step, om_nxt, om_cur, psi, psi_prev, u, v, uhat, vhat,
            dm, c_center, inv_dm2, cx2, cy2, alpha_x, alpha_y, nx, my,
        )
        total_iters += _solve_dst_thomas_fftw_f32(
            psi, om_nxt, dxx_dm2, kappa2, buf_pack32, thomas_g32, fftw_plan_ptr, nx, my
        )
        if local_step == steps:
            final_res = _exact_residual_inf_f64(psi, om_nxt, dxx_dm2, kappa2, nx, my)
        _apply_boundaries_and_uv(
            flux, om_nxt, psi, u, v, uhat, vhat, v_wall, dm_wall, nx, my, start_timestep + local_step, dt,
            boundary_layers, ia, ib, jet_amp, jet_freq, jet_psi_coeff, wall_sqrt_x2p1,
            inv_2dyy_dm2_wall, inv_dx2_dm2_wall, psi_top, u_top, v_top, uhat_top, vhat_top,
            psi_left, psi_right, u_left, u_right, v_left, v_right,
            uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
            inv_dy2_dm, inv_dx2_dm, inv_dy2, inv_dx2,
        )
        om_cur, om_nxt = om_nxt, om_cur
    if (steps & 1) == 1:
        _copy_full_f64(omega, om_cur, nx + 2, my + 2)
    if flux == 1:
        _flux_reconstruct(u, v, inv_dm, uhat, vhat, v_wall)
    return total_iters, final_res


@njit(**_NJIT_SER)
def _driver_dst2d_f64(
    extrap, flux, steps, start_timestep, nx, my, dt, tol, max_iter, boundary_layers,
    ia, ib, jet_amp, jet_freq, kappa2, kappa_a, cx2, cy2, alpha_x, alpha_y, inv_dy2, inv_dx2,
    omega, psi, u, v, dm, inv_dm, inv_dm2, c_center, dxx_dm2, inv_dy2_dm, inv_dx2_dm,
    jet_psi_coeff, wall_sqrt_x2p1, dm_wall, inv_2dyy_dm2_wall, inv_dx2_dm2_wall,
    psi_top, u_top, v_top, uhat_top, vhat_top,
    psi_left, psi_right, u_left, u_right, v_left, v_right,
    uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
    omega_buf, psi_prev, uhat, vhat, v_wall,
    buf_pack64, pos_inv_denom64, fftw_plan_ptr,
):
    if flux == 1:
        _flux_init(u, v, dm, uhat, vhat, v_wall)
    om_cur, om_nxt = omega, omega_buf
    total_iters = 0
    final_res = 0.0
    for local_step in range(1, steps + 1):
        _advance_omega_and_extrap(
            flux, extrap, local_step, om_nxt, om_cur, psi, psi_prev, u, v, uhat, vhat,
            dm, c_center, inv_dm2, cx2, cy2, alpha_x, alpha_y, nx, my,
        )
        total_iters += _solve_dst2d_fftw_f64(
            psi, om_nxt, dxx_dm2, kappa2, buf_pack64, pos_inv_denom64, fftw_plan_ptr, nx, my
        )
        if local_step == steps:
            final_res = _exact_residual_inf_f64(psi, om_nxt, dxx_dm2, kappa2, nx, my)
        _apply_boundaries_and_uv(
            flux, om_nxt, psi, u, v, uhat, vhat, v_wall, dm_wall, nx, my, start_timestep + local_step, dt,
            boundary_layers, ia, ib, jet_amp, jet_freq, jet_psi_coeff, wall_sqrt_x2p1,
            inv_2dyy_dm2_wall, inv_dx2_dm2_wall, psi_top, u_top, v_top, uhat_top, vhat_top,
            psi_left, psi_right, u_left, u_right, v_left, v_right,
            uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
            inv_dy2_dm, inv_dx2_dm, inv_dy2, inv_dx2,
        )
        om_cur, om_nxt = om_nxt, om_cur
    if (steps & 1) == 1:
        _copy_full_f64(omega, om_cur, nx + 2, my + 2)
    if flux == 1:
        _flux_reconstruct(u, v, inv_dm, uhat, vhat, v_wall)
    return total_iters, final_res


@njit(**_NJIT_SER)
def _driver_dst2d_f32(
    extrap, flux, steps, start_timestep, nx, my, dt, tol, max_iter, boundary_layers,
    ia, ib, jet_amp, jet_freq, kappa2, kappa_a, cx2, cy2, alpha_x, alpha_y, inv_dy2, inv_dx2,
    omega, psi, u, v, dm, inv_dm, inv_dm2, c_center, dxx_dm2, inv_dy2_dm, inv_dx2_dm,
    jet_psi_coeff, wall_sqrt_x2p1, dm_wall, inv_2dyy_dm2_wall, inv_dx2_dm2_wall,
    psi_top, u_top, v_top, uhat_top, vhat_top,
    psi_left, psi_right, u_left, u_right, v_left, v_right,
    uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
    omega_buf, psi_prev, uhat, vhat, v_wall,
    buf_pack32, pos_inv_denom32, fftw_plan_ptr,
):
    if flux == 1:
        _flux_init(u, v, dm, uhat, vhat, v_wall)
    om_cur, om_nxt = omega, omega_buf
    total_iters = 0
    final_res = 0.0
    for local_step in range(1, steps + 1):
        _advance_omega_and_extrap(
            flux, extrap, local_step, om_nxt, om_cur, psi, psi_prev, u, v, uhat, vhat,
            dm, c_center, inv_dm2, cx2, cy2, alpha_x, alpha_y, nx, my,
        )
        total_iters += _solve_dst2d_fftw_f32(
            psi, om_nxt, dxx_dm2, kappa2, buf_pack32, pos_inv_denom32, fftw_plan_ptr, nx, my
        )
        if local_step == steps:
            final_res = _exact_residual_inf_f64(psi, om_nxt, dxx_dm2, kappa2, nx, my)
        _apply_boundaries_and_uv(
            flux, om_nxt, psi, u, v, uhat, vhat, v_wall, dm_wall, nx, my, start_timestep + local_step, dt,
            boundary_layers, ia, ib, jet_amp, jet_freq, jet_psi_coeff, wall_sqrt_x2p1,
            inv_2dyy_dm2_wall, inv_dx2_dm2_wall, psi_top, u_top, v_top, uhat_top, vhat_top,
            psi_left, psi_right, u_left, u_right, v_left, v_right,
            uhat_left, uhat_right, vhat_left, vhat_right, side_dm_ratio_left, side_dm_ratio_right,
            inv_dy2_dm, inv_dx2_dm, inv_dy2, inv_dx2,
        )
        om_cur, om_nxt = om_nxt, om_cur
    if (steps & 1) == 1:
        _copy_full_f64(omega, om_cur, nx + 2, my + 2)
    if flux == 1:
        _flux_reconstruct(u, v, inv_dm, uhat, vhat, v_wall)
    return total_iters, final_res


# =============================================================================
# SciPy fallback step driver (only used when libfftw3 / libfftw3f is absent)
# =============================================================================


def _run_direct_scipy_fallback(
    plan: "SolverPlan",
    state: FlowState,
    steps: int,
    start_timestep: int,
) -> tuple[int, float]:
    """Fallback time loop for `dst_thomas` / `dst2d` when FFTW3 shared libraries are missing."""
    cfg = plan.config
    g = plan
    nx, my = cfg.nx, cfg.my
    omega, psi, u, v = state.omega, state.psi, state.u, state.v
    om_cur = omega
    om_nxt = g.omega_buf

    if plan.flux == 1:
        _flux_init(u, v, g.dm, g.uhat, g.vhat, g.v_wall)

    assert plan.fft_handle is not None
    handle = plan.fft_handle
    total_iters = 0
    final_res = 0.0

    for local_step in range(1, steps + 1):
        timestep = start_timestep + local_step
        _advance_omega_and_extrap(
            plan.flux, plan.extrap, local_step, om_nxt, om_cur, psi, g.psi_prev, u, v, g.uhat, g.vhat,
            g.dm, g.c_center, g.inv_dm2, g.cx2, g.cy2, g.alpha_x, g.alpha_y, nx, my,
        )

        if plan.solver == "dst_thomas":
            inv_2myp1 = 1.0 / (2.0 * (my + 1))
            if plan.mixed == 0:
                _fill_packed_rhs_f64(g.buf_pack64, psi, om_nxt, g.dxx_dm2, g.kappa2, inv_2myp1, nx, my)
                execute_dst_inplace(handle, g.buf_pack64)
                _thomas_x_tiled_f64(g.buf_pack64, g.thomas_g64, nx, my)
                execute_dst_inplace(handle, g.buf_pack64)
                _copy_packed_to_psi_f64(psi, g.buf_pack64, nx, my)
            else:
                _compute_residual_to_packed_f32(psi, om_nxt, g.dxx_dm2, g.kappa2, g.buf_pack32, inv_2myp1, nx, my)
                execute_dst_inplace(handle, g.buf_pack32)
                _thomas_x_tiled_f32(g.buf_pack32, g.thomas_g32, nx, my)
                execute_dst_inplace(handle, g.buf_pack32)
                _accumulate_packed_f32(psi, g.buf_pack32, nx, my)
        else:
            if plan.mixed == 0:
                _fill_packed_rhs_f64(g.buf_pack64, psi, om_nxt, g.dxx_dm2, g.kappa2, 1.0, nx, my)
                execute_dst_inplace(handle, g.buf_pack64)
                _mul_spectral_f64(g.buf_pack64, g.pos_inv_denom64, nx, my)
                execute_dst_inplace(handle, g.buf_pack64)
                _copy_packed_to_psi_f64(psi, g.buf_pack64, nx, my)
            else:
                _compute_residual_to_packed_f32(psi, om_nxt, g.dxx_dm2, g.kappa2, g.buf_pack32, 1.0, nx, my)
                execute_dst_inplace(handle, g.buf_pack32)
                _mul_spectral_f32(g.buf_pack32, g.pos_inv_denom32, nx, my)
                execute_dst_inplace(handle, g.buf_pack32)
                _accumulate_packed_f32(psi, g.buf_pack32, nx, my)

        total_iters += 1
        if local_step == steps:
            final_res = float(_exact_residual_inf_f64(psi, om_nxt, g.dxx_dm2, g.kappa2, nx, my))

        _apply_boundaries_and_uv(
            plan.flux, om_nxt, psi, u, v, g.uhat, g.vhat, g.v_wall, g.dm_wall, nx, my, timestep, cfg.dt,
            cfg.boundary_layers, g.ia, g.ib, cfg.jet_amplitude, cfg.jet_frequency,
            g.jet_psi_coeff, g.wall_sqrt_x2p1, g.inv_2dyy_dm2_wall, g.inv_dx2_dm2_wall,
            g.psi_top, g.u_top, g.v_top, g.uhat_top, g.vhat_top,
            g.psi_left, g.psi_right, g.u_left, g.u_right, g.v_left, g.v_right,
            g.uhat_left, g.uhat_right, g.vhat_left, g.vhat_right,
            g.side_dm_ratio_left, g.side_dm_ratio_right,
            g.inv_dy2_dm, g.inv_dx2_dm, g.inv_dy2, g.inv_dx2,
        )
        om_cur, om_nxt = om_nxt, om_cur

    if (steps & 1) == 1:
        omega[:, :] = om_cur
    if plan.flux == 1:
        _flux_reconstruct(u, v, g.inv_dm, g.uhat, g.vhat, g.v_wall)

    return total_iters, final_res


# =============================================================================
# Plan construction, workspace allocation, and public runner API
# =============================================================================


@dataclass(frozen=True)
class SolverMetrics:
    psi_iterations_total: int
    final_poisson_residual: float


@dataclass
class SolverPlan:
    """Precomputed tables, FFTW3 plans, and reusable workspaces for a Phase 2 configuration."""

    config: SimulationConfig
    solver: SolverName
    extrap: int
    mixed: int
    flux: int
    fftw_threads: int
    fft_backend: str
    fft_handle: FFTWPlanHandle | None

    # Grid scalars
    ia: int
    ib: int
    kappa2: float
    kappa_a: float
    cx2: float
    cy2: float
    alpha_x: float
    alpha_y: float
    inv_dy2: float
    inv_dx2: float
    omega_sor: float
    omega_line: float
    omega_mg_coarse: float
    mg_coarse_sweeps: int

    # Precomputed grid tables
    dm: np.ndarray
    inv_dm: np.ndarray
    inv_dm2: np.ndarray
    c_center: np.ndarray
    dxx_dm2: np.ndarray
    inv_dy2_dm: np.ndarray
    inv_dx2_dm: np.ndarray
    jet_psi_coeff: np.ndarray
    wall_sqrt_x2p1: np.ndarray
    dm_wall: np.ndarray
    inv_2dyy_dm2_wall: np.ndarray
    inv_dx2_dm2_wall: np.ndarray
    psi_top: np.ndarray
    u_top: np.ndarray
    v_top: np.ndarray
    uhat_top: np.ndarray
    vhat_top: np.ndarray
    psi_left: np.ndarray
    psi_right: np.ndarray
    u_left: np.ndarray
    u_right: np.ndarray
    v_left: np.ndarray
    v_right: np.ndarray
    uhat_left: np.ndarray
    uhat_right: np.ndarray
    vhat_left: np.ndarray
    vhat_right: np.ndarray
    side_dm_ratio_left: np.ndarray
    side_dm_ratio_right: np.ndarray

    # Reusable solver workspaces
    omega_buf: np.ndarray
    psi_prev: np.ndarray
    psi_buf: np.ndarray
    uhat: np.ndarray
    vhat: np.ndarray
    v_wall: np.ndarray
    src64: np.ndarray
    r0_64: np.ndarray
    d32_a: np.ndarray
    d32_b: np.ndarray
    src32: np.ndarray
    r0_32: np.ndarray
    z_all64: np.ndarray
    z_all32: np.ndarray
    z4_64: np.ndarray
    z4_32: np.ndarray
    inv_d_y64: np.ndarray
    g_y64: np.ndarray
    inv_d_y32: np.ndarray
    g_y32: np.ndarray

    # Multigrid hierarchy pools
    mg_u64: np.ndarray
    mg_src64: np.ndarray
    mg_r64: np.ndarray
    mg_inv_d64: np.ndarray
    mg_g64: np.ndarray
    mg_u32: np.ndarray
    mg_src32: np.ndarray
    mg_r32: np.ndarray
    mg_inv_d32: np.ndarray
    mg_g32: np.ndarray
    mg_nxs: np.ndarray
    mg_mys: np.ndarray
    mg_u_offs: np.ndarray
    mg_th_offs: np.ndarray
    mg_n_levels: int

    # Direct spectral / Fourier-Thomas workspaces & factors
    buf_pack64: np.ndarray
    buf_pack32: np.ndarray
    thomas_g64: np.ndarray
    thomas_g32: np.ndarray
    pos_inv_denom64: np.ndarray
    pos_inv_denom32: np.ndarray


def _build_mg_hierarchy(nx: int, my: int, kappa2: float):
    """Build full-coarsening MG level dimensions and flat Thomas/grid pools."""
    dims: list[tuple[int, int]] = [(nx, my)]
    cx, cy = nx, my
    while (cx + 1) % 2 == 0 and (cy + 1) % 2 == 0 and min(cx, cy) > 24:
        nx_c = (cx + 1) // 2 - 1
        my_c = (cy + 1) // 2 - 1
        if nx_c < 3 or my_c < 3:
            break
        dims.append((nx_c, my_c))
        cx, cy = nx_c, my_c

    n_levels = len(dims)
    nxs = np.array([d[0] for d in dims], dtype=np.int64)
    mys = np.array([d[1] for d in dims], dtype=np.int64)

    u_offs = np.zeros(n_levels, dtype=np.int64)
    th_offs = np.zeros(n_levels, dtype=np.int64)
    u_cursor = 0
    th_cursor = 0
    for lvl, (lx, ly) in enumerate(dims):
        th_offs[lvl] = th_cursor
        th_cursor += ly
        if lvl == 0:
            u_offs[lvl] = 0
        else:
            u_offs[lvl] = u_cursor
            u_cursor += (lx + 2) * (ly + 2)

    pool_u_size = max(1, u_cursor)
    u64 = np.zeros(pool_u_size, dtype=np.float64)
    src64 = np.zeros(pool_u_size, dtype=np.float64)
    r64 = np.zeros(pool_u_size, dtype=np.float64)
    u32 = np.zeros(pool_u_size, dtype=np.float32)
    src32 = np.zeros(pool_u_size, dtype=np.float32)
    r32 = np.zeros(pool_u_size, dtype=np.float32)

    inv_d64 = np.empty(th_cursor, dtype=np.float64)
    g64 = np.empty(th_cursor, dtype=np.float64)
    for lvl, (_, ly) in enumerate(dims):
        id_l, g_l = _make_thomas_y_factors(ly, kappa2)
        off = th_offs[lvl]
        inv_d64[off : off + ly] = id_l
        g64[off : off + ly] = g_l
    inv_d32 = inv_d64.astype(np.float32)
    g32 = g64.astype(np.float32)

    c_nx, c_my = dims[-1]
    rho_c = math.cos(math.pi / (c_nx + 1)) / (1.0 + kappa2 * (1.0 - math.cos(math.pi / (c_my + 1))))
    omega_coarse = 2.0 / (1.0 + math.sqrt(max(1.0e-12, 1.0 - rho_c * rho_c)))
    coarse_sweeps = 20

    return (
        u64,
        src64,
        r64,
        inv_d64,
        g64,
        u32,
        src32,
        r32,
        inv_d32,
        g32,
        nxs,
        mys,
        u_offs,
        th_offs,
        n_levels,
        omega_coarse,
        coarse_sweeps,
    )


def build_solver_plan(
    config: SimulationConfig,
    solver: SolverName,
    extrap: int = 0,
    mixed: int = 0,
    flux: int = 0,
    *,
    fftw_threads: int | None = None,
    force_scipy: bool = False,
) -> SolverPlan:
    """Precompute grid reciprocals, solver LU/spectral tables, and FFTW3 plans."""
    if solver not in SOLVERS:
        raise ValueError(f"unknown solver {solver!r}; expected one of {SOLVERS}")
    extrap = int(bool(extrap))
    mixed = int(bool(mixed))
    flux = int(bool(flux))

    grid = make_grid(config)
    nx, my = config.nx, config.my
    ia = config.jet_start if config.jet_start is not None else nx + 4
    ib = config.jet_end if config.jet_end is not None else nx + 4

    inv_dm = 1.0 / grid.dm
    inv_dm2 = 1.0 / grid.dm2
    c_center = 1.0 - grid.alpha * inv_dm2
    dxx_dm2 = grid.dxx * grid.dm2
    inv_dy2 = 1.0 / grid.dy2
    inv_dx2 = 1.0 / grid.dx2
    inv_dy2_dm = inv_dy2 * inv_dm
    inv_dx2_dm = inv_dx2 * inv_dm

    amewa = (ia - ((nx + 1) // 2 + 1)) * grid.dx
    base_prim = -0.5 * amewa * math.sqrt(amewa * amewa + 1.0) - 0.5 * math.sinh(amewa)
    jet_psi_coeff = np.zeros(nx + 2, dtype=np.float64)
    for p in range(nx + 2):
        fi = p + 1
        if ia <= fi <= ib:
            xp = float(grid.x[p])
            prim = base_prim + 0.5 * xp * math.sqrt(xp * xp + 1.0) + 0.5 * math.sinh(xp)
            jet_psi_coeff[p] = -config.jet_amplitude * prim
        elif fi > ib:
            jet_psi_coeff[p] = jet_psi_coeff[ib - 1]

    wall_sqrt_x2p1 = np.sqrt(grid.x * grid.x + 1.0)
    dm_wall = np.ascontiguousarray(grid.dm[:, 0])
    inv_2dyy_dm2_wall = np.ascontiguousarray(1.0 / (2.0 * grid.dyy) * inv_dm2[:, 0])
    inv_dx2_dm2_wall = np.ascontiguousarray(inv_dx2 * inv_dm2[:, 0])

    y_top_m1 = float(grid.y[-1] - 1.0)
    psi_top = np.ascontiguousarray((grid.x + config.circulation) * y_top_m1)
    u_top = np.ascontiguousarray((grid.x + config.circulation) * inv_dm[:, -1])
    v_top = np.ascontiguousarray(-y_top_m1 * inv_dm[:, -1])
    uhat_top = np.ascontiguousarray(grid.x + config.circulation)
    vhat_top = np.full(nx + 2, -y_top_m1, dtype=np.float64)

    ym1 = grid.y - 1.0
    psi_left = np.ascontiguousarray((grid.x[0] + config.circulation) * ym1)
    psi_right = np.ascontiguousarray((grid.x[-1] + config.circulation) * ym1)
    u_left = np.ascontiguousarray((grid.x[0] + config.circulation) * inv_dm[0, :])
    u_right = np.ascontiguousarray((grid.x[-1] + config.circulation) * inv_dm[-1, :])
    v_left = np.ascontiguousarray(-ym1 * inv_dm[0, :])
    v_right = np.ascontiguousarray(-ym1 * inv_dm[-1, :])
    uhat_left = np.full(my + 2, grid.x[0] + config.circulation, dtype=np.float64)
    uhat_right = np.full(my + 2, grid.x[-1] + config.circulation, dtype=np.float64)
    vhat_left = np.ascontiguousarray(-ym1)
    vhat_right = np.ascontiguousarray(-ym1)
    side_dm_ratio_left = np.ascontiguousarray(grid.dm[0, :] * inv_dm[1, :])
    side_dm_ratio_right = np.ascontiguousarray(grid.dm[-1, :] * inv_dm[-2, :])

    rho_j = (math.cos(math.pi / (nx + 1)) + grid.kappa2 * math.cos(math.pi / (my + 1))) / (1.0 + grid.kappa2)
    omega_sor = 2.0 / (1.0 + math.sqrt(max(1.0e-15, 1.0 - rho_j * rho_j)))

    rho_lj = math.cos(math.pi / (nx + 1)) / (1.0 + grid.kappa2 * (1.0 - math.cos(math.pi / (my + 1))))
    omega_line = 2.0 / (1.0 + math.sqrt(max(1.0e-15, 1.0 - rho_lj * rho_lj)))

    inv_d_y64, g_y64 = _make_thomas_y_factors(my, grid.kappa2)
    inv_d_y32 = inv_d_y64.astype(np.float32)
    g_y32 = g_y64.astype(np.float32)

    (
        mg_u64,
        mg_src64,
        mg_r64,
        mg_inv_d64,
        mg_g64,
        mg_u32,
        mg_src32,
        mg_r32,
        mg_inv_d32,
        mg_g32,
        mg_nxs,
        mg_mys,
        mg_u_offs,
        mg_th_offs,
        mg_n_levels,
        omega_mg_coarse,
        mg_coarse_sweeps,
    ) = _build_mg_hierarchy(nx, my, grid.kappa2)

    nt = default_fftw_threads() if fftw_threads is None else max(1, int(fftw_threads))
    precision = "float32" if mixed == 1 else "float64"

    lam_y_pos = 2.0 * (1.0 - np.cos(np.pi * np.arange(1, my + 1, dtype=np.float64) / (my + 1)))
    d_l = 2.0 + grid.kappa2 * lam_y_pos
    thomas_g64 = np.empty((nx, my), dtype=np.float64)
    thomas_g64[0, :] = 1.0 / d_l
    for i in range(1, nx):
        thomas_g64[i, :] = 1.0 / (d_l - thomas_g64[i - 1, :])
    thomas_g32 = thomas_g64.astype(np.float32)

    lam_x_pos = 2.0 * (1.0 - np.cos(np.pi * np.arange(1, nx + 1, dtype=np.float64) / (nx + 1)))
    denom_pos = lam_x_pos[:, None] + grid.kappa2 * lam_y_pos[None, :]
    norm_2d = 4.0 * (nx + 1) * (my + 1)
    pos_inv_denom64 = np.ascontiguousarray(1.0 / (norm_2d * denom_pos))
    pos_inv_denom32 = pos_inv_denom64.astype(np.float32)

    fft_handle: FFTWPlanHandle | None = None
    fft_backend = "none"
    effective_nt = 1
    if solver == "dst_thomas":
        fft_handle = get_fftw_plan("dst1d_axis1", nx, my, precision=precision, nthreads=nt, force_scipy=force_scipy)
        fft_backend = fft_handle.backend
        effective_nt = fft_handle.nthreads
    elif solver == "dst2d":
        fft_handle = get_fftw_plan("dst2d", nx, my, precision=precision, nthreads=nt, force_scipy=force_scipy)
        fft_backend = fft_handle.backend
        effective_nt = fft_handle.nthreads

    shape = (nx + 2, my + 2)
    return SolverPlan(
        config=config,
        solver=solver,
        extrap=extrap,
        mixed=mixed,
        flux=flux,
        fftw_threads=effective_nt,
        fft_backend=fft_backend,
        fft_handle=fft_handle,
        ia=ia,
        ib=ib,
        kappa2=grid.kappa2,
        kappa_a=grid.kappa_a,
        cx2=grid.cx2,
        cy2=grid.cy2,
        alpha_x=grid.alpha_x,
        alpha_y=grid.alpha_y,
        inv_dy2=inv_dy2,
        inv_dx2=inv_dx2,
        omega_sor=omega_sor,
        omega_line=omega_line,
        omega_mg_coarse=omega_mg_coarse,
        mg_coarse_sweeps=mg_coarse_sweeps,
        dm=grid.dm,
        inv_dm=inv_dm,
        inv_dm2=inv_dm2,
        c_center=c_center,
        dxx_dm2=dxx_dm2,
        inv_dy2_dm=inv_dy2_dm,
        inv_dx2_dm=inv_dx2_dm,
        jet_psi_coeff=jet_psi_coeff,
        wall_sqrt_x2p1=wall_sqrt_x2p1,
        dm_wall=dm_wall,
        inv_2dyy_dm2_wall=inv_2dyy_dm2_wall,
        inv_dx2_dm2_wall=inv_dx2_dm2_wall,
        psi_top=psi_top,
        u_top=u_top,
        v_top=v_top,
        uhat_top=uhat_top,
        vhat_top=vhat_top,
        psi_left=psi_left,
        psi_right=psi_right,
        u_left=u_left,
        u_right=u_right,
        v_left=v_left,
        v_right=v_right,
        uhat_left=uhat_left,
        uhat_right=uhat_right,
        vhat_left=vhat_left,
        vhat_right=vhat_right,
        side_dm_ratio_left=side_dm_ratio_left,
        side_dm_ratio_right=side_dm_ratio_right,
        omega_buf=np.empty(shape, dtype=np.float64),
        psi_prev=np.empty(shape, dtype=np.float64),
        psi_buf=np.empty(shape, dtype=np.float64),
        uhat=np.empty(shape, dtype=np.float64),
        vhat=np.empty(shape, dtype=np.float64),
        v_wall=np.empty(nx + 2, dtype=np.float64),
        src64=np.zeros(shape, dtype=np.float64),
        r0_64=np.zeros(shape, dtype=np.float64),
        d32_a=np.zeros(shape, dtype=np.float32),
        d32_b=np.zeros(shape, dtype=np.float32),
        src32=np.zeros(shape, dtype=np.float32),
        r0_32=np.zeros(shape, dtype=np.float32),
        z_all64=np.empty((nx + 2, my), dtype=np.float64),
        z_all32=np.empty((nx + 2, my), dtype=np.float32),
        z4_64=np.empty((my, 4), dtype=np.float64),
        z4_32=np.empty((my, 4), dtype=np.float32),
        inv_d_y64=inv_d_y64,
        g_y64=g_y64,
        inv_d_y32=inv_d_y32,
        g_y32=g_y32,
        mg_u64=mg_u64,
        mg_src64=mg_src64,
        mg_r64=mg_r64,
        mg_inv_d64=mg_inv_d64,
        mg_g64=mg_g64,
        mg_u32=mg_u32,
        mg_src32=mg_src32,
        mg_r32=mg_r32,
        mg_inv_d32=mg_inv_d32,
        mg_g32=mg_g32,
        mg_nxs=mg_nxs,
        mg_mys=mg_mys,
        mg_u_offs=mg_u_offs,
        mg_th_offs=mg_th_offs,
        mg_n_levels=mg_n_levels,
        buf_pack64=np.empty((nx, my), dtype=np.float64),
        buf_pack32=np.empty((nx, my), dtype=np.float32),
        thomas_g64=thomas_g64,
        thomas_g32=thomas_g32,
        pos_inv_denom64=pos_inv_denom64,
        pos_inv_denom32=pos_inv_denom32,
    )


def run_with_plan(
    plan: SolverPlan,
    steps: int,
    state: FlowState | None = None,
    *,
    start_timestep: int = 0,
    in_place: bool = False,
) -> tuple[FlowState, SolverMetrics]:
    """Execute `steps` timesteps using a prebuilt `SolverPlan` (zero allocation in hot path)."""
    cfg = plan.config
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    if state is None:
        state = initial_state(cfg)
    elif not in_place:
        state = state.copy()

    if steps == 0:
        return state, SolverMetrics(psi_iterations_total=0, final_poisson_residual=0.0)

    if plan.fft_handle is not None and plan.fft_handle.backend == "scipy":
        total_iters, final_res = _run_direct_scipy_fallback(plan, state, steps, start_timestep)
        return state, SolverMetrics(
            psi_iterations_total=int(total_iters),
            final_poisson_residual=float(final_res),
        )

    common = (
        plan.extrap,
        plan.flux,
        int(steps),
        int(start_timestep),
        cfg.nx,
        cfg.my,
        cfg.dt,
        cfg.tolerance,
        cfg.max_psi_iterations,
        cfg.boundary_layers,
        plan.ia,
        plan.ib,
        cfg.jet_amplitude,
        cfg.jet_frequency,
        plan.kappa2,
        plan.kappa_a,
        plan.cx2,
        plan.cy2,
        plan.alpha_x,
        plan.alpha_y,
        plan.inv_dy2,
        plan.inv_dx2,
        state.omega,
        state.psi,
        state.u,
        state.v,
        plan.dm,
        plan.inv_dm,
        plan.inv_dm2,
        plan.c_center,
        plan.dxx_dm2,
        plan.inv_dy2_dm,
        plan.inv_dx2_dm,
        plan.jet_psi_coeff,
        plan.wall_sqrt_x2p1,
        plan.dm_wall,
        plan.inv_2dyy_dm2_wall,
        plan.inv_dx2_dm2_wall,
        plan.psi_top,
        plan.u_top,
        plan.v_top,
        plan.uhat_top,
        plan.vhat_top,
        plan.psi_left,
        plan.psi_right,
        plan.u_left,
        plan.u_right,
        plan.v_left,
        plan.v_right,
        plan.uhat_left,
        plan.uhat_right,
        plan.vhat_left,
        plan.vhat_right,
        plan.side_dm_ratio_left,
        plan.side_dm_ratio_right,
        plan.omega_buf,
        plan.psi_prev,
        plan.uhat,
        plan.vhat,
        plan.v_wall,
    )

    s = plan.solver
    m = plan.mixed
    if s == "jacobi":
        if m == 0:
            total_iters, final_res = _driver_jacobi_f64(*common, plan.psi_buf, plan.src64)
        else:
            total_iters, final_res = _driver_jacobi_f32(*common, plan.d32_a, plan.d32_b, plan.src32)
    elif s == "rbsor":
        if m == 0:
            total_iters, final_res = _driver_rbsor_f64(*common, plan.src64, plan.omega_sor)
        else:
            total_iters, final_res = _driver_rbsor_f32(*common, plan.d32_a, plan.src32, plan.omega_sor)
    elif s == "linesor":
        if m == 0:
            total_iters, final_res = _driver_linesor_f64(
                *common, plan.src64, plan.inv_d_y64, plan.g_y64, plan.z_all64, plan.omega_line
            )
        else:
            total_iters, final_res = _driver_linesor_f32(
                *common, plan.d32_a, plan.src32, plan.inv_d_y32, plan.g_y32, plan.z_all32, plan.omega_line
            )
    elif s == "mg":
        if m == 0:
            total_iters, final_res = _driver_mg_f64(
                *common,
                plan.src64,
                plan.r0_64,
                plan.mg_u64,
                plan.mg_src64,
                plan.mg_r64,
                plan.mg_inv_d64,
                plan.mg_g64,
                plan.z_all64,
                plan.z4_64,
                plan.mg_nxs,
                plan.mg_mys,
                plan.mg_u_offs,
                plan.mg_th_offs,
                plan.mg_n_levels,
                plan.omega_mg_coarse,
                plan.mg_coarse_sweeps,
            )
        else:
            total_iters, final_res = _driver_mg_f32(
                *common,
                plan.d32_a,
                plan.src32,
                plan.r0_32,
                plan.mg_u32,
                plan.mg_src32,
                plan.mg_r32,
                plan.mg_inv_d32,
                plan.mg_g32,
                plan.z_all32,
                plan.z4_32,
                plan.mg_nxs,
                plan.mg_mys,
                plan.mg_u_offs,
                plan.mg_th_offs,
                plan.mg_n_levels,
                plan.omega_mg_coarse,
                plan.mg_coarse_sweeps,
            )
    elif s == "dst_thomas":
        assert plan.fft_handle is not None
        if m == 0:
            total_iters, final_res = _driver_dst_thomas_f64(
                *common, plan.buf_pack64, plan.thomas_g64, plan.fft_handle.plan_ptr
            )
        else:
            total_iters, final_res = _driver_dst_thomas_f32(
                *common, plan.buf_pack32, plan.thomas_g32, plan.fft_handle.plan_ptr
            )
    else:  # dst2d
        assert plan.fft_handle is not None
        if m == 0:
            total_iters, final_res = _driver_dst2d_f64(
                *common, plan.buf_pack64, plan.pos_inv_denom64, plan.fft_handle.plan_ptr
            )
        else:
            total_iters, final_res = _driver_dst2d_f32(
                *common, plan.buf_pack32, plan.pos_inv_denom32, plan.fft_handle.plan_ptr
            )

    return state, SolverMetrics(
        psi_iterations_total=int(total_iters),
        final_poisson_residual=float(final_res),
    )


def run_numerical_solver(
    config: SimulationConfig,
    steps: int,
    *,
    solver: SolverName = "dst2d",
    extrap: int = 0,
    mixed: int = 0,
    flux: int = 0,
    state: FlowState | None = None,
    start_timestep: int = 0,
    fftw_threads: int | None = None,
    force_scipy: bool = False,
) -> tuple[FlowState, SolverMetrics]:
    """Convenience entry point building a plan and running `steps` timesteps."""
    plan = build_solver_plan(
        config,
        solver=solver,
        extrap=extrap,
        mixed=mixed,
        flux=flux,
        fftw_threads=fftw_threads,
        force_scipy=force_scipy,
    )
    return run_with_plan(plan, steps, state=state, start_timestep=start_timestep)

"""Phase 1 Python Standard Code Optimization Suite (P1-P5, 2^5 = 32 combinations).

Implements the exact same Jacobi stream-function / explicit vorticity-transport
scheme as ``PythonCFC/pfi_solver.py`` across all 32 combinations of 5 orthogonal
binary standard code optimizations:

- P1 (precomp_alg): Loop-invariant RHS precomputation + algebraic strength
  reduction / reciprocal & boundary lookup tables.
- P2 (pingpong_inplace): Zero-copy buffer ping-pong & preallocated scratch /
  in-place NumPy ufuncs (eliminating per-iteration allocations & full copies).
- P3 (jit_compile): Numba LLVM native compilation of the full timestep loop.
- P4 (simd_fastmath): Branchless SIMD vectorization + fastmath/boundscheck=False
  + vectorized/hoisted boundary updates.
- P5 (parallel): Multi-threaded parallel execution (Numba ``prange`` when P3=1;
  ``ThreadPoolExecutor`` row-chunked interior ufuncs when P3=0).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from PythonCFC.pfi_solver import (
    FORTRAN_PI,
    FlowState,
    Grid,
    SimulationConfig,
    initial_state,
    make_grid,
)

DEFAULT_NUMBA_THREADS = 7
DEFAULT_NUMPY_THREADS = 4


@dataclass(frozen=True)
class StdFlags:
    """Binary configuration for the 5 Phase-1 Python standard optimizations."""

    p1: bool = False  # precomp_alg
    p2: bool = False  # pingpong_inplace
    p3: bool = False  # jit_compile
    p4: bool = False  # simd_fastmath
    p5: bool = False  # parallel

    @property
    def code(self) -> str:
        return (
            f"{int(self.p1)}{int(self.p2)}{int(self.p3)}{int(self.p4)}{int(self.p5)}"
        )

    @property
    def label(self) -> str:
        return f"P_std_{self.code}"

    def as_dict(self) -> dict[str, int]:
        return {
            "P1": int(self.p1),
            "P2": int(self.p2),
            "P3": int(self.p3),
            "P4": int(self.p4),
            "P5": int(self.p5),
        }


@dataclass(frozen=True)
class StdRunResult:
    """Output of a single standard-optimization solver execution."""

    state: FlowState
    psi_iterations_total: int
    final_poisson_residual: float


@dataclass(frozen=True)
class PrecomputedGrid:
    """Time-invariant reciprocal, RHS-coefficient, and boundary lookup tables (P1=1)."""

    inv_dm: np.ndarray
    inv_dm2: np.ndarray
    one_minus_alpha_inv_dm2: np.ndarray
    inv_dy2_dm: np.ndarray
    inv_dx2_dm: np.ndarray
    neg_inv_dx2_dm: np.ndarray
    cx2_dm: np.ndarray
    cy2_dm: np.ndarray
    rhs_coeff: np.ndarray
    c_x: float
    c_y: float
    jet_psi_coeff: np.ndarray
    sqrt_x2_plus_1: np.ndarray
    inv_2dyy_dm2_lower: np.ndarray
    inv_dx2_dm2_lower: np.ndarray
    upper_psi: np.ndarray
    upper_u: np.ndarray
    upper_v: np.ndarray
    left_psi: np.ndarray
    left_u: np.ndarray
    left_v: np.ndarray
    right_psi: np.ndarray
    right_u: np.ndarray
    right_v: np.ndarray


@lru_cache(maxsize=32)
def make_precomputed_grid(config: SimulationConfig) -> PrecomputedGrid:
    """Build and cache time-invariant strength-reduction & boundary tables for P1=1."""
    grid = make_grid(config)
    inv_dm = np.ascontiguousarray(1.0 / grid.dm, dtype=np.float64)
    inv_dm2 = np.ascontiguousarray(1.0 / grid.dm2, dtype=np.float64)
    one_minus_alpha_inv_dm2 = np.ascontiguousarray(
        1.0 - grid.alpha * inv_dm2, dtype=np.float64
    )
    inv_dy2_dm = np.ascontiguousarray(1.0 / (grid.dy2 * grid.dm), dtype=np.float64)
    inv_dx2_dm = np.ascontiguousarray(1.0 / (grid.dx2 * grid.dm), dtype=np.float64)
    neg_inv_dx2_dm = np.ascontiguousarray(-inv_dx2_dm, dtype=np.float64)
    cx2_dm = np.ascontiguousarray(grid.cx2 * grid.dm, dtype=np.float64)
    cy2_dm = np.ascontiguousarray(grid.cy2 * grid.dm, dtype=np.float64)
    rhs_coeff = np.ascontiguousarray(
        (grid.kappa_a * grid.dxx) * grid.dm2, dtype=np.float64
    )

    ia = config.jet_start if config.jet_start is not None else config.nx + 4
    ib = config.jet_end if config.jet_end is not None else config.nx + 4
    amewa = (ia - ((config.nx + 1) // 2 + 1)) * grid.dx
    sqrt_x2_plus_1 = np.ascontiguousarray(
        np.sqrt(grid.x * grid.x + 1.0), dtype=np.float64
    )
    jet_psi_coeff = np.zeros(config.nx + 2, dtype=np.float64)
    if config.jet_start is not None and config.jet_end is not None:
        base_term = -0.5 * amewa * np.sqrt(amewa * amewa + 1.0) - 0.5 * np.sinh(amewa)
        for p in range(config.nx + 2):
            fi = p + 1
            if ia <= fi <= ib:
                xp = grid.x[p]
                primitive = base_term + 0.5 * xp * sqrt_x2_plus_1[p] + 0.5 * np.sinh(xp)
                jet_psi_coeff[p] = -config.jet_amplitude * primitive
            elif fi > ib:
                jet_psi_coeff[p] = jet_psi_coeff[ib - 1]

    inv_2dyy_dm2_lower = np.ascontiguousarray(
        1.0 / (2.0 * grid.dyy * grid.dm2[:, 0]), dtype=np.float64
    )
    inv_dx2_dm2_lower = np.ascontiguousarray(
        1.0 / (grid.dx2 * grid.dm2[:, 0]), dtype=np.float64
    )

    y_top_m1 = grid.y[-1] - 1.0
    upper_psi = np.ascontiguousarray((grid.x + config.circulation) * y_top_m1, dtype=np.float64)
    upper_u = np.ascontiguousarray((grid.x + config.circulation) * inv_dm[:, -1], dtype=np.float64)
    upper_v = np.ascontiguousarray(-y_top_m1 * inv_dm[:, -1], dtype=np.float64)

    yq_m1 = grid.y[1:-1] - 1.0
    left_psi = np.ascontiguousarray((grid.x[0] + config.circulation) * yq_m1, dtype=np.float64)
    left_u = np.ascontiguousarray((grid.x[0] + config.circulation) * inv_dm[0, 1:-1], dtype=np.float64)
    left_v = np.ascontiguousarray(-yq_m1 * inv_dm[0, 1:-1], dtype=np.float64)
    right_psi = np.ascontiguousarray((grid.x[-1] + config.circulation) * yq_m1, dtype=np.float64)
    right_u = np.ascontiguousarray((grid.x[-1] + config.circulation) * inv_dm[-1, 1:-1], dtype=np.float64)
    right_v = np.ascontiguousarray(-yq_m1 * inv_dm[-1, 1:-1], dtype=np.float64)

    return PrecomputedGrid(
        inv_dm=inv_dm,
        inv_dm2=inv_dm2,
        one_minus_alpha_inv_dm2=one_minus_alpha_inv_dm2,
        inv_dy2_dm=inv_dy2_dm,
        inv_dx2_dm=inv_dx2_dm,
        neg_inv_dx2_dm=neg_inv_dx2_dm,
        cx2_dm=cx2_dm,
        cy2_dm=cy2_dm,
        rhs_coeff=rhs_coeff,
        c_x=float(grid.kappa_a),
        c_y=float(grid.kappa_a * grid.kappa2),
        jet_psi_coeff=jet_psi_coeff,
        sqrt_x2_plus_1=sqrt_x2_plus_1,
        inv_2dyy_dm2_lower=inv_2dyy_dm2_lower,
        inv_dx2_dm2_lower=inv_dx2_dm2_lower,
        upper_psi=upper_psi,
        upper_u=upper_u,
        upper_v=upper_v,
        left_psi=left_psi,
        left_u=left_u,
        left_v=left_v,
        right_psi=right_psi,
        right_u=right_u,
        right_v=right_v,
    )


def _compute_residual_numpy(psi: np.ndarray, omega: np.ndarray, grid: Grid) -> float:
    lap = (
        psi[2:, 1:-1]
        + psi[:-2, 1:-1]
        + grid.kappa2 * (psi[1:-1, 2:] + psi[1:-1, :-2])
        - 2.0 * (1.0 + grid.kappa2) * psi[1:-1, 1:-1]
    )
    rhs = -grid.dxx * omega[1:-1, 1:-1] * grid.dm2[1:-1, 1:-1]
    return float(np.max(np.abs(lap - rhs)))


# ---------------------------------------------------------------------------
# Branch A: Pure NumPy Solver (P3 = 0, all 16 combinations of P1, P2, P4, P5)
# ---------------------------------------------------------------------------


def _row_chunks(nx: int, n_workers: int) -> list[tuple[int, int]]:
    """Partition interior row indices [1, nx+1) into contiguous chunks."""
    n_workers = max(1, min(n_workers, nx))
    base, rem = divmod(nx, n_workers)
    chunks: list[tuple[int, int]] = []
    start = 1
    for w in range(n_workers):
        stop = start + base + (1 if w < rem else 0)
        chunks.append((start, stop))
        start = stop
    return chunks


def _omega_chunk_numpy(
    omega: np.ndarray,
    old_omega: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    grid: Grid,
    pre: PrecomputedGrid | None,
    i0: int,
    i1: int,
    p1: bool,
    p2: bool,
    tmp1: np.ndarray | None,
    tmp2: np.ndarray | None,
    tmp3: np.ndarray | None,
) -> None:
    if not p2:
        if p1:
            assert pre is not None
            omega[i0:i1, 1:-1] = (
                old_omega[i0:i1, 1:-1] * pre.one_minus_alpha_inv_dm2[i0:i1, 1:-1]
                + pre.inv_dm2[i0:i1, 1:-1]
                * (
                    old_omega[i0 + 1 : i1 + 1, 1:-1]
                    * (-pre.cx2_dm[i0 + 1 : i1 + 1, 1:-1] * u[i0 + 1 : i1 + 1, 1:-1] + grid.alpha_x)
                    + old_omega[i0 - 1 : i1 - 1, 1:-1]
                    * (pre.cx2_dm[i0 - 1 : i1 - 1, 1:-1] * u[i0 - 1 : i1 - 1, 1:-1] + grid.alpha_x)
                    + old_omega[i0:i1, 2:]
                    * (-pre.cy2_dm[i0:i1, 2:] * v[i0:i1, 2:] + grid.alpha_y)
                    + old_omega[i0:i1, :-2]
                    * (pre.cy2_dm[i0:i1, :-2] * v[i0:i1, :-2] + grid.alpha_y)
                )
            )
        else:
            dm2_s = grid.dm2[i0:i1, 1:-1]
            omega[i0:i1, 1:-1] = (
                old_omega[i0:i1, 1:-1] * (1.0 - grid.alpha / dm2_s)
                + old_omega[i0 + 1 : i1 + 1, 1:-1]
                * (-grid.cx2 * u[i0 + 1 : i1 + 1, 1:-1] * grid.dm[i0 + 1 : i1 + 1, 1:-1] + grid.alpha_x)
                / dm2_s
                + old_omega[i0 - 1 : i1 - 1, 1:-1]
                * (grid.cx2 * u[i0 - 1 : i1 - 1, 1:-1] * grid.dm[i0 - 1 : i1 - 1, 1:-1] + grid.alpha_x)
                / dm2_s
                + old_omega[i0:i1, 2:]
                * (-grid.cy2 * v[i0:i1, 2:] * grid.dm[i0:i1, 2:] + grid.alpha_y)
                / dm2_s
                + old_omega[i0:i1, :-2]
                * (grid.cy2 * v[i0:i1, :-2] * grid.dm[i0:i1, :-2] + grid.alpha_y)
                / dm2_s
            )
        return

    # P2=1: zero-allocation in-place ufunc path into preallocated scratch buffers.
    assert tmp1 is not None and tmp2 is not None and tmp3 is not None
    t1 = tmp1[i0 - 1 : i1 - 1]
    t2 = tmp2[i0 - 1 : i1 - 1]
    acc = tmp3[i0 - 1 : i1 - 1]
    dst = omega[i0:i1, 1:-1]

    if p1:
        assert pre is not None
        # +x neighbor
        np.multiply(pre.cx2_dm[i0 + 1 : i1 + 1, 1:-1], u[i0 + 1 : i1 + 1, 1:-1], out=t1)
        np.subtract(grid.alpha_x, t1, out=t1)
        np.multiply(old_omega[i0 + 1 : i1 + 1, 1:-1], t1, out=acc)
        # -x neighbor
        np.multiply(pre.cx2_dm[i0 - 1 : i1 - 1, 1:-1], u[i0 - 1 : i1 - 1, 1:-1], out=t1)
        np.add(t1, grid.alpha_x, out=t1)
        np.multiply(old_omega[i0 - 1 : i1 - 1, 1:-1], t1, out=t2)
        np.add(acc, t2, out=acc)
        # +y neighbor
        np.multiply(pre.cy2_dm[i0:i1, 2:], v[i0:i1, 2:], out=t1)
        np.subtract(grid.alpha_y, t1, out=t1)
        np.multiply(old_omega[i0:i1, 2:], t1, out=t2)
        np.add(acc, t2, out=acc)
        # -y neighbor
        np.multiply(pre.cy2_dm[i0:i1, :-2], v[i0:i1, :-2], out=t1)
        np.add(t1, grid.alpha_y, out=t1)
        np.multiply(old_omega[i0:i1, :-2], t1, out=t2)
        np.add(acc, t2, out=acc)
        # Combine with center term
        np.multiply(acc, pre.inv_dm2[i0:i1, 1:-1], out=acc)
        np.multiply(old_omega[i0:i1, 1:-1], pre.one_minus_alpha_inv_dm2[i0:i1, 1:-1], out=dst)
        np.add(dst, acc, out=dst)
    else:
        dm2_s = grid.dm2[i0:i1, 1:-1]
        # Center term
        np.divide(grid.alpha, dm2_s, out=t1)
        np.subtract(1.0, t1, out=t1)
        np.multiply(old_omega[i0:i1, 1:-1], t1, out=dst)
        # +x neighbor
        np.multiply(u[i0 + 1 : i1 + 1, 1:-1], grid.dm[i0 + 1 : i1 + 1, 1:-1], out=t1)
        np.multiply(t1, -grid.cx2, out=t1)
        np.add(t1, grid.alpha_x, out=t1)
        np.multiply(old_omega[i0 + 1 : i1 + 1, 1:-1], t1, out=t1)
        np.divide(t1, dm2_s, out=t1)
        np.add(dst, t1, out=dst)
        # -x neighbor
        np.multiply(u[i0 - 1 : i1 - 1, 1:-1], grid.dm[i0 - 1 : i1 - 1, 1:-1], out=t1)
        np.multiply(t1, grid.cx2, out=t1)
        np.add(t1, grid.alpha_x, out=t1)
        np.multiply(old_omega[i0 - 1 : i1 - 1, 1:-1], t1, out=t1)
        np.divide(t1, dm2_s, out=t1)
        np.add(dst, t1, out=dst)
        # +y neighbor
        np.multiply(v[i0:i1, 2:], grid.dm[i0:i1, 2:], out=t1)
        np.multiply(t1, -grid.cy2, out=t1)
        np.add(t1, grid.alpha_y, out=t1)
        np.multiply(old_omega[i0:i1, 2:], t1, out=t1)
        np.divide(t1, dm2_s, out=t1)
        np.add(dst, t1, out=dst)
        # -y neighbor
        np.multiply(v[i0:i1, :-2], grid.dm[i0:i1, :-2], out=t1)
        np.multiply(t1, grid.cy2, out=t1)
        np.add(t1, grid.alpha_y, out=t1)
        np.multiply(old_omega[i0:i1, :-2], t1, out=t1)
        np.divide(t1, dm2_s, out=t1)
        np.add(dst, t1, out=dst)


def _jacobi_chunk_numpy(
    src: np.ndarray,
    dst: np.ndarray,
    omega: np.ndarray,
    rhs: np.ndarray | None,
    grid: Grid,
    pre: PrecomputedGrid | None,
    i0: int,
    i1: int,
    p1: bool,
    p2: bool,
    p4: bool,
    tmp1: np.ndarray | None,
    tmp2: np.ndarray | None,
) -> float:
    if not p2:
        if p1:
            assert pre is not None and rhs is not None
            dst[i0:i1, 1:-1] = (
                rhs[i0 - 1 : i1 - 1]
                + pre.c_x * (src[i0 + 1 : i1 + 1, 1:-1] + src[i0 - 1 : i1 - 1, 1:-1])
                + pre.c_y * (src[i0:i1, 2:] + src[i0:i1, :-2])
            )
        else:
            dst[i0:i1, 1:-1] = grid.kappa_a * (
                grid.dxx * omega[i0:i1, 1:-1] * grid.dm2[i0:i1, 1:-1]
                + src[i0 + 1 : i1 + 1, 1:-1]
                + src[i0 - 1 : i1 - 1, 1:-1]
                + grid.kappa2 * (src[i0:i1, 2:] + src[i0:i1, :-2])
            )
        if p4:
            # Contiguous C-order row slice avoids non-contiguous 2D strided temporary.
            return float(np.abs(dst[i0:i1] - src[i0:i1]).max())
        return float(np.max(np.abs(dst[i0:i1, :] - src[i0:i1, :])))

    assert tmp1 is not None and tmp2 is not None
    t1 = tmp1[i0 - 1 : i1 - 1]
    t2 = tmp2[i0 - 1 : i1 - 1]
    if p1:
        assert pre is not None and rhs is not None
        np.add(src[i0 + 1 : i1 + 1, 1:-1], src[i0 - 1 : i1 - 1, 1:-1], out=t1)
        np.multiply(t1, pre.c_x, out=t1)
        np.add(src[i0:i1, 2:], src[i0:i1, :-2], out=t2)
        np.multiply(t2, pre.c_y, out=t2)
        np.add(t1, t2, out=t1)
        np.add(t1, rhs[i0 - 1 : i1 - 1], out=t1)
    else:
        np.multiply(omega[i0:i1, 1:-1], grid.dm2[i0:i1, 1:-1], out=t1)
        np.multiply(t1, grid.dxx, out=t1)
        np.add(t1, src[i0 + 1 : i1 + 1, 1:-1], out=t1)
        np.add(t1, src[i0 - 1 : i1 - 1, 1:-1], out=t1)
        np.add(src[i0:i1, 2:], src[i0:i1, :-2], out=t2)
        np.multiply(t2, grid.kappa2, out=t2)
        np.add(t1, t2, out=t1)
        np.multiply(t1, grid.kappa_a, out=t1)
    dst[i0:i1, 1:-1] = t1
    np.subtract(t1, src[i0:i1, 1:-1], out=t1)
    np.abs(t1, out=t1)
    return float(t1.max())


def _uv_chunk_numpy(
    psi: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    grid: Grid,
    pre: PrecomputedGrid | None,
    i0: int,
    i1: int,
    p1: bool,
    p2: bool,
) -> None:
    if p2:
        u_dst = u[i0:i1, 1:-1]
        v_dst = v[i0:i1, 1:-1]
        np.subtract(psi[i0:i1, 2:], psi[i0:i1, :-2], out=u_dst)
        np.subtract(psi[i0 + 1 : i1 + 1, 1:-1], psi[i0 - 1 : i1 - 1, 1:-1], out=v_dst)
        if p1:
            assert pre is not None
            np.multiply(u_dst, pre.inv_dy2_dm[i0:i1, 1:-1], out=u_dst)
            np.multiply(v_dst, pre.neg_inv_dx2_dm[i0:i1, 1:-1], out=v_dst)
        else:
            np.divide(u_dst, grid.dy2, out=u_dst)
            np.divide(u_dst, grid.dm[i0:i1, 1:-1], out=u_dst)
            np.divide(v_dst, -grid.dx2, out=v_dst)
            np.divide(v_dst, grid.dm[i0:i1, 1:-1], out=v_dst)
    else:
        if p1:
            assert pre is not None
            u[i0:i1, 1:-1] = (psi[i0:i1, 2:] - psi[i0:i1, :-2]) * pre.inv_dy2_dm[i0:i1, 1:-1]
            v[i0:i1, 1:-1] = (
                psi[i0 + 1 : i1 + 1, 1:-1] - psi[i0 - 1 : i1 - 1, 1:-1]
            ) * pre.neg_inv_dx2_dm[i0:i1, 1:-1]
        else:
            u[i0:i1, 1:-1] = (
                (psi[i0:i1, 2:] - psi[i0:i1, :-2]) / grid.dy2 / grid.dm[i0:i1, 1:-1]
            )
            v[i0:i1, 1:-1] = -(
                (psi[i0 + 1 : i1 + 1, 1:-1] - psi[i0 - 1 : i1 - 1, 1:-1])
                / grid.dx2
                / grid.dm[i0:i1, 1:-1]
            )


def _boundaries_numpy_std(
    omega: np.ndarray,
    psi: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    config: SimulationConfig,
    grid: Grid,
    pre: PrecomputedGrid | None,
    timestep: int,
    p1: bool,
    p2: bool,
    p4: bool,
    pool: ThreadPoolExecutor | None,
    chunks: list[tuple[int, int]],
    lower_psi_buf: np.ndarray | None,
    lower_v_buf: np.ndarray | None,
) -> None:
    t = timestep * config.dt
    ia = config.jet_start if config.jet_start is not None else config.nx + 4
    ib = config.jet_end if config.jet_end is not None else config.nx + 4
    frequency_factor = float(np.sin(2.0 * FORTRAN_PI * config.jet_frequency * t))
    nx, my = config.nx, config.my

    if not p4:
        # Scalar Python lower-wall loop (matching baseline pfi_solver.py structure).
        amewa = (ia - ((nx + 1) // 2 + 1)) * grid.dx
        for p in range(nx + 2):
            fortran_i = p + 1
            if p1:
                assert pre is not None
                psi[p, 0] = pre.jet_psi_coeff[p] * frequency_factor
                omega[p, 0] = (
                    (7.0 * psi[p, 0] - 8.0 * psi[p, 1] + psi[p, 2])
                    * pre.inv_2dyy_dm2_lower[p]
                )
            else:
                psi[p, 0] = 0.0
                if ia <= fortran_i <= ib:
                    xp = grid.x[p]
                    primitive = (
                        -0.5 * amewa * np.sqrt(amewa * amewa + 1.0)
                        - 0.5 * np.sinh(amewa)
                        + 0.5 * xp * np.sqrt(xp * xp + 1.0)
                        + 0.5 * np.sinh(xp)
                    )
                    psi[p, 0] = -config.jet_amplitude * primitive * frequency_factor
                if fortran_i > ib:
                    psi[p, 0] = psi[ib - 1, 0]
                omega[p, 0] = (
                    (7.0 * psi[p, 0] - 8.0 * psi[p, 1] + psi[p, 2])
                    / (2.0 * grid.dyy)
                    / grid.dm2[p, 0]
                )
            u[p, 0] = 0.0
            v[p, 0] = 0.0
            if ia < fortran_i < ib:
                v[p, 0] = config.jet_amplitude * frequency_factor
            if ia - 1 <= fortran_i <= ib + 1:
                if p1:
                    assert pre is not None
                    omega[p, 0] += (
                        v[p + 1, 0] * pre.sqrt_x2_plus_1[p + 1]
                        - v[p - 1, 0] * pre.sqrt_x2_plus_1[p - 1]
                    ) * pre.inv_dx2_dm2_lower[p]
                else:
                    omega[p, 0] += (
                        v[p + 1, 0] * np.sqrt(grid.x[p + 1] ** 2 + 1.0)
                        - v[p - 1, 0] * np.sqrt(grid.x[p - 1] ** 2 + 1.0)
                    ) / grid.dx2 / grid.dm2[p, 0]
            omega[p, -1] = 0.0
            if p1:
                assert pre is not None
                psi[p, -1] = pre.upper_psi[p]
                u[p, -1] = pre.upper_u[p]
                v[p, -1] = pre.upper_v[p]
            else:
                psi[p, -1] = (grid.x[p] + config.circulation) * (grid.y[-1] - 1.0)
                u[p, -1] = (grid.x[p] + config.circulation) / grid.dm[p, -1]
                v[p, -1] = -(grid.y[-1] - 1.0) / grid.dm[p, -1]

        q = np.arange(1, my + 1)
        low = q + 1 <= config.boundary_layers
        if p1:
            assert pre is not None
            omega[0, q] = np.where(low, omega[1, q], 0.0)
            psi[0, q] = np.where(low, psi[1, q], pre.left_psi)
            u[0, q] = np.where(low, u[1, q], pre.left_u)
            v[0, q] = np.where(low, v[1, q], pre.left_v)
            omega[-1, q] = np.where(low, omega[-2, q], 0.0)
            psi[-1, q] = np.where(low, psi[-2, q], pre.right_psi)
            u[-1, q] = np.where(low, u[-2, q], pre.right_u)
            v[-1, q] = np.where(low, v[-2, q], pre.right_v)
        else:
            for i, neighbor in ((0, 1), (-1, -2)):
                omega[i, q] = np.where(low, omega[neighbor, q], 0.0)
                psi[i, q] = np.where(
                    low,
                    psi[neighbor, q],
                    (grid.x[i] + config.circulation) * (grid.y[q] - 1.0),
                )
                u[i, q] = np.where(
                    low, u[neighbor, q], (grid.x[i] + config.circulation) / grid.dm[i, q]
                )
                v[i, q] = np.where(
                    low, v[neighbor, q], -(grid.y[q] - 1.0) / grid.dm[i, q]
                )
    else:
        # P4=1: Fully vectorized boundary updates preserving the exact Fortran
        # v(i+1, 0) lag (previous step's v[p+1, 0]) and v(i-1, 0) current value.
        lower_psi = lower_psi_buf if (p2 and lower_psi_buf is not None) else np.empty(nx + 2, dtype=np.float64)
        lower_v = lower_v_buf if (p2 and lower_v_buf is not None) else np.empty(nx + 2, dtype=np.float64)
        lower_v.fill(0.0)
        if p1:
            assert pre is not None
            np.multiply(pre.jet_psi_coeff, frequency_factor, out=lower_psi)
        else:
            lower_psi.fill(0.0)
            if config.jet_start is not None and config.jet_end is not None:
                amewa = (ia - ((nx + 1) // 2 + 1)) * grid.dx
                xs = grid.x[ia - 1 : ib]
                prim = (
                    -0.5 * amewa * np.sqrt(amewa * amewa + 1.0)
                    - 0.5 * np.sinh(amewa)
                    + 0.5 * xs * np.sqrt(xs * xs + 1.0)
                    + 0.5 * np.sinh(xs)
                )
                lower_psi[ia - 1 : ib] = -config.jet_amplitude * prim * frequency_factor
                lower_psi[ib:] = lower_psi[ib - 1]

        psi[:, 0] = lower_psi
        if p1:
            assert pre is not None
            omega[:, 0] = (
                (7.0 * lower_psi - 8.0 * psi[:, 1] + psi[:, 2]) * pre.inv_2dyy_dm2_lower
            )
        else:
            omega[:, 0] = (
                (7.0 * lower_psi - 8.0 * psi[:, 1] + psi[:, 2])
                / (2.0 * grid.dyy)
                / grid.dm2[:, 0]
            )
        u[:, 0] = 0.0
        if config.jet_start is not None and config.jet_end is not None:
            lower_v[ia : ib - 1] = config.jet_amplitude * frequency_factor
            # Exact Fortran lag: v_plus uses PREVIOUS step v[:, 0], v_minus uses NEW lower_v.
            v_plus = v[ia - 1 : ib + 2, 0]
            v_minus = lower_v[ia - 3 : ib]
            if p1:
                assert pre is not None
                omega[ia - 2 : ib + 1, 0] += (
                    v_plus * pre.sqrt_x2_plus_1[ia - 1 : ib + 2]
                    - v_minus * pre.sqrt_x2_plus_1[ia - 3 : ib]
                ) * pre.inv_dx2_dm2_lower[ia - 2 : ib + 1]
            else:
                omega[ia - 2 : ib + 1, 0] += (
                    v_plus * np.sqrt(grid.x[ia - 1 : ib + 2] ** 2 + 1.0)
                    - v_minus * np.sqrt(grid.x[ia - 3 : ib] ** 2 + 1.0)
                ) / grid.dx2 / grid.dm2[ia - 2 : ib + 1, 0]
        v[:, 0] = lower_v

        omega[:, -1] = 0.0
        if p1:
            assert pre is not None
            psi[:, -1] = pre.upper_psi
            u[:, -1] = pre.upper_u
            v[:, -1] = pre.upper_v
        else:
            y_top_m1 = grid.y[-1] - 1.0
            psi[:, -1] = (grid.x + config.circulation) * y_top_m1
            u[:, -1] = (grid.x + config.circulation) / grid.dm[:, -1]
            v[:, -1] = -y_top_m1 / grid.dm[:, -1]

        # Contiguous split-slice left/right boundary updates (no np.where mask).
        bl_end = max(1, min(config.boundary_layers, my + 1))
        if bl_end > 1:
            omega[0, 1:bl_end] = omega[1, 1:bl_end]
            psi[0, 1:bl_end] = psi[1, 1:bl_end]
            u[0, 1:bl_end] = u[1, 1:bl_end]
            v[0, 1:bl_end] = v[1, 1:bl_end]
            omega[-1, 1:bl_end] = omega[-2, 1:bl_end]
            psi[-1, 1:bl_end] = psi[-2, 1:bl_end]
            u[-1, 1:bl_end] = u[-2, 1:bl_end]
            v[-1, 1:bl_end] = v[-2, 1:bl_end]
        if bl_end <= my:
            omega[0, bl_end:-1] = 0.0
            omega[-1, bl_end:-1] = 0.0
            if p1:
                assert pre is not None
                sl = slice(bl_end - 1, my)
                psi[0, bl_end:-1] = pre.left_psi[sl]
                u[0, bl_end:-1] = pre.left_u[sl]
                v[0, bl_end:-1] = pre.left_v[sl]
                psi[-1, bl_end:-1] = pre.right_psi[sl]
                u[-1, bl_end:-1] = pre.right_u[sl]
                v[-1, bl_end:-1] = pre.right_v[sl]
            else:
                yq_m1 = grid.y[bl_end:-1] - 1.0
                psi[0, bl_end:-1] = (grid.x[0] + config.circulation) * yq_m1
                u[0, bl_end:-1] = (grid.x[0] + config.circulation) / grid.dm[0, bl_end:-1]
                v[0, bl_end:-1] = -yq_m1 / grid.dm[0, bl_end:-1]
                psi[-1, bl_end:-1] = (grid.x[-1] + config.circulation) * yq_m1
                u[-1, bl_end:-1] = (grid.x[-1] + config.circulation) / grid.dm[-1, bl_end:-1]
                v[-1, bl_end:-1] = -yq_m1 / grid.dm[-1, bl_end:-1]

    # Interior velocity updates.
    if pool is None:
        _uv_chunk_numpy(psi, u, v, grid, pre, 1, nx + 1, p1, p2)
    else:
        futs = [
            pool.submit(_uv_chunk_numpy, psi, u, v, grid, pre, i0, i1, p1, p2)
            for i0, i1 in chunks
        ]
        for fut in futs:
            fut.result()


def _run_numpy_std(
    config: SimulationConfig,
    steps: int,
    flags: StdFlags,
    state: FlowState,
    *,
    numpy_threads: int = DEFAULT_NUMPY_THREADS,
    measure_final_residual: bool = True,
) -> StdRunResult:
    grid = make_grid(config)
    pre = make_precomputed_grid(config) if flags.p1 else None
    nx, my = config.nx, config.my
    p1, p2, p4, p5 = flags.p1, flags.p2, flags.p4, flags.p5

    omega, psi, u, v = state.omega, state.psi, state.u, state.v

    # Preallocated scratch buffers (ONLY when P2=1).
    old_omega = np.empty_like(omega) if p2 else None
    buf_b = np.empty_like(psi) if p2 else None
    tmp1 = np.empty((nx, my), dtype=np.float64) if p2 else None
    tmp2 = np.empty((nx, my), dtype=np.float64) if p2 else None
    tmp3 = np.empty((nx, my), dtype=np.float64) if p2 else None
    rhs = np.empty((nx, my), dtype=np.float64) if (p1 and p2) else None
    lower_psi_buf = np.empty(nx + 2, dtype=np.float64) if (p2 and p4) else None
    lower_v_buf = np.empty(nx + 2, dtype=np.float64) if (p2 and p4) else None

    chunks = _row_chunks(nx, numpy_threads) if p5 else [(1, nx + 1)]
    pool = ThreadPoolExecutor(max_workers=len(chunks)) if p5 else None

    psi_iterations_total = 0
    final_residual = 0.0

    try:
        for timestep in range(1, steps + 1):
            # 1. Vorticity transport step.
            if p2:
                assert old_omega is not None
                # Zero-copy swap: all omega boundaries are overwritten later in _boundaries.
                old_omega, omega = omega, old_omega
            else:
                old_omega = omega.copy()

            if pool is None:
                _omega_chunk_numpy(
                    omega, old_omega, u, v, grid, pre, 1, nx + 1, p1, p2, tmp1, tmp2, tmp3
                )
            else:
                futs = [
                    pool.submit(
                        _omega_chunk_numpy,
                        omega,
                        old_omega,
                        u,
                        v,
                        grid,
                        pre,
                        i0,
                        i1,
                        p1,
                        p2,
                        tmp1,
                        tmp2,
                        tmp3,
                    )
                    for i0, i1 in chunks
                ]
                for fut in futs:
                    fut.result()

            # 2. Optional loop-invariant RHS precomputation (P1=1).
            if p1:
                assert pre is not None
                if p2:
                    assert rhs is not None
                    np.multiply(omega[1:-1, 1:-1], pre.rhs_coeff[1:-1, 1:-1], out=rhs)
                else:
                    rhs = omega[1:-1, 1:-1] * pre.rhs_coeff[1:-1, 1:-1]

            # 3. Jacobi stream-function Poisson solve.
            difference = 1.0
            count = 0
            if p2:
                assert buf_b is not None
                # Sync ONLY the 4 boundary strips once per timestep before ping-ponging.
                buf_b[0, :] = psi[0, :]
                buf_b[-1, :] = psi[-1, :]
                buf_b[:, 0] = psi[:, 0]
                buf_b[:, -1] = psi[:, -1]
                src = psi
                dst = buf_b
                while difference > config.tolerance:
                    if count >= config.max_psi_iterations:
                        raise RuntimeError("stream-function solve did not converge")
                    if pool is None:
                        difference = _jacobi_chunk_numpy(
                            src, dst, omega, rhs, grid, pre, 1, nx + 1, p1, True, p4, tmp1, tmp2
                        )
                    else:
                        futs = [
                            pool.submit(
                                _jacobi_chunk_numpy,
                                src,
                                dst,
                                omega,
                                rhs,
                                grid,
                                pre,
                                i0,
                                i1,
                                p1,
                                True,
                                p4,
                                tmp1,
                                tmp2,
                            )
                            for i0, i1 in chunks
                        ]
                        difference = max(fut.result() for fut in futs)
                    src, dst = dst, src
                    count += 1
                psi = src
                buf_b = dst
            else:
                while difference > config.tolerance:
                    if count >= config.max_psi_iterations:
                        raise RuntimeError("stream-function solve did not converge")
                    old_psi = psi.copy()
                    if pool is None:
                        difference = _jacobi_chunk_numpy(
                            old_psi, psi, omega, rhs, grid, pre, 1, nx + 1, p1, False, p4, None, None
                        )
                    else:
                        futs = [
                            pool.submit(
                                _jacobi_chunk_numpy,
                                old_psi,
                                psi,
                                omega,
                                rhs,
                                grid,
                                pre,
                                i0,
                                i1,
                                p1,
                                False,
                                p4,
                                None,
                                None,
                            )
                            for i0, i1 in chunks
                        ]
                        difference = max(fut.result() for fut in futs)
                    count += 1

            psi_iterations_total += count

            if measure_final_residual and timestep == steps:
                final_residual = _compute_residual_numpy(psi, omega, grid)

            # 4. Boundaries and velocities.
            _boundaries_numpy_std(
                omega,
                psi,
                u,
                v,
                config,
                grid,
                pre,
                timestep,
                p1,
                p2,
                p4,
                pool,
                chunks,
                lower_psi_buf,
                lower_v_buf,
            )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    return StdRunResult(
        state=FlowState(omega, psi, u, v),
        psi_iterations_total=psi_iterations_total,
        final_poisson_residual=final_residual,
    )


# ---------------------------------------------------------------------------
# Branch B: Numba LLVM JIT Solver (P3 = 1, all 16 combinations of P1, P2, P4, P5)
# ---------------------------------------------------------------------------


def _njit_opts(p4: bool, p5: bool) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "parallel": p5,
        "fastmath": p4,
        "boundscheck": not p4,
        "nogil": p4,
    }
    if p4:
        opts["error_model"] = "numpy"
    return opts


@lru_cache(maxsize=8)
def _make_omega_kernel(p1: bool, p4: bool, p5: bool) -> Any:
    from numba import njit, prange

    loop_range = prange if p5 else range
    opts = _njit_opts(p4, p5)

    if p1 and p4:

        @njit(**opts)
        def _omega(
            omega,
            old_omega,
            u,
            v,
            dm,
            dm2,
            inv_dm2,
            one_minus_alpha_inv_dm2,
            cx2_dm,
            cy2_dm,
            cx2,
            cy2,
            alpha_x,
            alpha_y,
            alpha,
        ):
            nx = omega.shape[0] - 2
            my = omega.shape[1] - 2
            for i in loop_range(1, nx + 1):
                ow_c = old_omega[i]
                ow_p = old_omega[i + 1]
                ow_m = old_omega[i - 1]
                u_p = u[i + 1]
                u_m = u[i - 1]
                v_c = v[i]
                cxd_p = cx2_dm[i + 1]
                cxd_m = cx2_dm[i - 1]
                cyd_c = cy2_dm[i]
                c0_c = one_minus_alpha_inv_dm2[i]
                id2_c = inv_dm2[i]
                om_c = omega[i]
                for j in range(1, my + 1):
                    om_c[j] = ow_c[j] * c0_c[j] + id2_c[j] * (
                        ow_p[j] * (-cxd_p[j] * u_p[j] + alpha_x)
                        + ow_m[j] * (cxd_m[j] * u_m[j] + alpha_x)
                        + ow_c[j + 1] * (-cyd_c[j + 1] * v_c[j + 1] + alpha_y)
                        + ow_c[j - 1] * (cyd_c[j - 1] * v_c[j - 1] + alpha_y)
                    )

        return _omega

    if p1:

        @njit(**opts)
        def _omega(
            omega,
            old_omega,
            u,
            v,
            dm,
            dm2,
            inv_dm2,
            one_minus_alpha_inv_dm2,
            cx2_dm,
            cy2_dm,
            cx2,
            cy2,
            alpha_x,
            alpha_y,
            alpha,
        ):
            nx = omega.shape[0] - 2
            my = omega.shape[1] - 2
            for i in loop_range(1, nx + 1):
                for j in range(1, my + 1):
                    omega[i, j] = (
                        old_omega[i, j] * one_minus_alpha_inv_dm2[i, j]
                        + inv_dm2[i, j]
                        * (
                            old_omega[i + 1, j]
                            * (-cx2_dm[i + 1, j] * u[i + 1, j] + alpha_x)
                            + old_omega[i - 1, j]
                            * (cx2_dm[i - 1, j] * u[i - 1, j] + alpha_x)
                            + old_omega[i, j + 1]
                            * (-cy2_dm[i, j + 1] * v[i, j + 1] + alpha_y)
                            + old_omega[i, j - 1]
                            * (cy2_dm[i, j - 1] * v[i, j - 1] + alpha_y)
                        )
                    )

        return _omega

    @njit(**opts)
    def _omega(
        omega,
        old_omega,
        u,
        v,
        dm,
        dm2,
        inv_dm2,
        one_minus_alpha_inv_dm2,
        cx2_dm,
        cy2_dm,
        cx2,
        cy2,
        alpha_x,
        alpha_y,
        alpha,
    ):
        nx = omega.shape[0] - 2
        my = omega.shape[1] - 2
        for i in loop_range(1, nx + 1):
            for j in range(1, my + 1):
                d2 = dm2[i, j]
                omega[i, j] = (
                    old_omega[i, j] * (1.0 - alpha / d2)
                    + old_omega[i + 1, j]
                    * (-cx2 * u[i + 1, j] * dm[i + 1, j] + alpha_x)
                    / d2
                    + old_omega[i - 1, j]
                    * (cx2 * u[i - 1, j] * dm[i - 1, j] + alpha_x)
                    / d2
                    + old_omega[i, j + 1]
                    * (-cy2 * v[i, j + 1] * dm[i, j + 1] + alpha_y)
                    / d2
                    + old_omega[i, j - 1]
                    * (cy2 * v[i, j - 1] * dm[i, j - 1] + alpha_y)
                    / d2
                )

    return _omega


@lru_cache(maxsize=4)
def _make_rhs_kernel(p4: bool, p5: bool) -> Any:
    from numba import njit, prange

    loop_range = prange if p5 else range
    opts = _njit_opts(p4, p5)

    if p4:

        @njit(**opts)
        def _rhs(rhs, omega, rhs_coeff):
            nx = omega.shape[0] - 2
            my = omega.shape[1] - 2
            for i in loop_range(1, nx + 1):
                om_c = omega[i]
                rc_c = rhs_coeff[i]
                r_c = rhs[i]
                for j in range(1, my + 1):
                    r_c[j] = om_c[j] * rc_c[j]

        return _rhs

    @njit(**opts)
    def _rhs(rhs, omega, rhs_coeff):
        nx = omega.shape[0] - 2
        my = omega.shape[1] - 2
        for i in loop_range(1, nx + 1):
            for j in range(1, my + 1):
                rhs[i, j] = omega[i, j] * rhs_coeff[i, j]

    return _rhs


@lru_cache(maxsize=16)
def _make_jacobi_kernel(p1: bool, p2: bool, p4: bool, p5: bool) -> Any:
    """Build specialized Jacobi solver with ONLY the active (P1, P2, P4, P5) codepath."""
    from numba import njit, prange

    loop_range = prange if p5 else range
    opts = _njit_opts(p4, p5)

    if p4:
        # P4=1: Branchless integer-predicate reduction enables full ARM64 NEON .2d SIMD.
        if p1 and p2:

            @njit(**opts)
            def _jacobi(psi, buf_b, omega, dm2, rhs, dxx, kappa2, kappa_a, c_x, c_y, tol, max_iters):
                nx = psi.shape[0] - 2
                my = psi.shape[1] - 2
                for j in range(my + 2):
                    buf_b[0, j] = psi[0, j]
                    buf_b[nx + 1, j] = psi[nx + 1, j]
                for i in range(1, nx + 1):
                    buf_b[i, 0] = psi[i, 0]
                    buf_b[i, my + 1] = psi[i, my + 1]
                src = psi
                dst = buf_b
                count = 0
                keep_going = True
                while keep_going:
                    if count >= max_iters:
                        break
                    ex = 0
                    for i in loop_range(1, nx + 1):
                        sp = src[i + 1]
                        sm = src[i - 1]
                        sc = src[i]
                        dc = dst[i]
                        rc = rhs[i]
                        rex = 0
                        for j in range(1, my + 1):
                            val = rc[j] + c_x * (sp[j] + sm[j]) + c_y * (sc[j + 1] + sc[j - 1])
                            dc[j] = val
                            rex += abs(val - sc[j]) > tol
                        ex += rex
                    src, dst = dst, src
                    count += 1
                    keep_going = ex > 0
                if keep_going:
                    raise RuntimeError("stream-function solve did not converge")
                return src, dst, count

            return _jacobi

        if p1 and not p2:

            @njit(**opts)
            def _jacobi(psi, buf_b, omega, dm2, rhs, dxx, kappa2, kappa_a, c_x, c_y, tol, max_iters):
                nx = psi.shape[0] - 2
                my = psi.shape[1] - 2
                count = 0
                keep_going = True
                while keep_going:
                    if count >= max_iters:
                        break
                    for i in loop_range(nx + 2):
                        p_r = psi[i]
                        b_r = buf_b[i]
                        for j in range(my + 2):
                            b_r[j] = p_r[j]
                    ex = 0
                    for i in loop_range(1, nx + 1):
                        sp = buf_b[i + 1]
                        sm = buf_b[i - 1]
                        sc = buf_b[i]
                        dc = psi[i]
                        rc = rhs[i]
                        rex = 0
                        for j in range(1, my + 1):
                            val = rc[j] + c_x * (sp[j] + sm[j]) + c_y * (sc[j + 1] + sc[j - 1])
                            dc[j] = val
                            rex += abs(val - sc[j]) > tol
                        ex += rex
                    count += 1
                    keep_going = ex > 0
                if keep_going:
                    raise RuntimeError("stream-function solve did not converge")
                return psi, buf_b, count

            return _jacobi

        if (not p1) and p2:

            @njit(**opts)
            def _jacobi(psi, buf_b, omega, dm2, rhs, dxx, kappa2, kappa_a, c_x, c_y, tol, max_iters):
                nx = psi.shape[0] - 2
                my = psi.shape[1] - 2
                for j in range(my + 2):
                    buf_b[0, j] = psi[0, j]
                    buf_b[nx + 1, j] = psi[nx + 1, j]
                for i in range(1, nx + 1):
                    buf_b[i, 0] = psi[i, 0]
                    buf_b[i, my + 1] = psi[i, my + 1]
                src = psi
                dst = buf_b
                count = 0
                keep_going = True
                while keep_going:
                    if count >= max_iters:
                        break
                    ex = 0
                    for i in loop_range(1, nx + 1):
                        sp = src[i + 1]
                        sm = src[i - 1]
                        sc = src[i]
                        dc = dst[i]
                        om_c = omega[i]
                        d2_c = dm2[i]
                        rex = 0
                        for j in range(1, my + 1):
                            val = kappa_a * (
                                dxx * om_c[j] * d2_c[j]
                                + sp[j]
                                + sm[j]
                                + kappa2 * (sc[j + 1] + sc[j - 1])
                            )
                            dc[j] = val
                            rex += abs(val - sc[j]) > tol
                        ex += rex
                    src, dst = dst, src
                    count += 1
                    keep_going = ex > 0
                if keep_going:
                    raise RuntimeError("stream-function solve did not converge")
                return src, dst, count

            return _jacobi

        # not p1 and not p2, p4=True
        @njit(**opts)
        def _jacobi(psi, buf_b, omega, dm2, rhs, dxx, kappa2, kappa_a, c_x, c_y, tol, max_iters):
            nx = psi.shape[0] - 2
            my = psi.shape[1] - 2
            count = 0
            keep_going = True
            while keep_going:
                if count >= max_iters:
                    break
                for i in loop_range(nx + 2):
                    p_r = psi[i]
                    b_r = buf_b[i]
                    for j in range(my + 2):
                        b_r[j] = p_r[j]
                ex = 0
                for i in loop_range(1, nx + 1):
                    sp = buf_b[i + 1]
                    sm = buf_b[i - 1]
                    sc = buf_b[i]
                    dc = psi[i]
                    om_c = omega[i]
                    d2_c = dm2[i]
                    rex = 0
                    for j in range(1, my + 1):
                        val = kappa_a * (
                            dxx * om_c[j] * d2_c[j]
                            + sp[j]
                            + sm[j]
                            + kappa2 * (sc[j + 1] + sc[j - 1])
                        )
                        dc[j] = val
                        rex += abs(val - sc[j]) > tol
                    ex += rex
                count += 1
                keep_going = ex > 0
            if keep_going:
                raise RuntimeError("stream-function solve did not converge")
            return psi, buf_b, count

        return _jacobi

    # P4=0: Branch-based max reduction (fastmath=False, boundscheck=True).
    if p1 and p2:

        @njit(**opts)
        def _jacobi(psi, buf_b, omega, dm2, rhs, dxx, kappa2, kappa_a, c_x, c_y, tol, max_iters):
            nx = psi.shape[0] - 2
            my = psi.shape[1] - 2
            row_max = np.empty(nx, dtype=np.float64)
            for j in range(my + 2):
                buf_b[0, j] = psi[0, j]
                buf_b[nx + 1, j] = psi[nx + 1, j]
            for i in range(1, nx + 1):
                buf_b[i, 0] = psi[i, 0]
                buf_b[i, my + 1] = psi[i, my + 1]
            src = psi
            dst = buf_b
            count = 0
            difference = 1.0
            while difference > tol:
                if count >= max_iters:
                    break
                for i in loop_range(1, nx + 1):
                    maximum = 0.0
                    for j in range(1, my + 1):
                        val = (
                            rhs[i, j]
                            + c_x * (src[i + 1, j] + src[i - 1, j])
                            + c_y * (src[i, j + 1] + src[i, j - 1])
                        )
                        dst[i, j] = val
                        delta = abs(val - src[i, j])
                        if delta > maximum:
                            maximum = delta
                    row_max[i - 1] = maximum
                m = 0.0
                for i in range(nx):
                    if row_max[i] > m:
                        m = row_max[i]
                difference = m
                src, dst = dst, src
                count += 1
            if difference > tol:
                raise RuntimeError("stream-function solve did not converge")
            return src, dst, count

        return _jacobi

    if p1 and not p2:

        @njit(**opts)
        def _jacobi(psi, buf_b, omega, dm2, rhs, dxx, kappa2, kappa_a, c_x, c_y, tol, max_iters):
            nx = psi.shape[0] - 2
            my = psi.shape[1] - 2
            row_max = np.empty(nx, dtype=np.float64)
            count = 0
            difference = 1.0
            while difference > tol:
                if count >= max_iters:
                    break
                for i in loop_range(nx + 2):
                    for j in range(my + 2):
                        buf_b[i, j] = psi[i, j]
                for i in loop_range(1, nx + 1):
                    maximum = 0.0
                    for j in range(1, my + 1):
                        val = (
                            rhs[i, j]
                            + c_x * (buf_b[i + 1, j] + buf_b[i - 1, j])
                            + c_y * (buf_b[i, j + 1] + buf_b[i, j - 1])
                        )
                        psi[i, j] = val
                        delta = abs(val - buf_b[i, j])
                        if delta > maximum:
                            maximum = delta
                    row_max[i - 1] = maximum
                m = 0.0
                for i in range(nx):
                    if row_max[i] > m:
                        m = row_max[i]
                difference = m
                count += 1
            if difference > tol:
                raise RuntimeError("stream-function solve did not converge")
            return psi, buf_b, count

        return _jacobi

    if (not p1) and p2:

        @njit(**opts)
        def _jacobi(psi, buf_b, omega, dm2, rhs, dxx, kappa2, kappa_a, c_x, c_y, tol, max_iters):
            nx = psi.shape[0] - 2
            my = psi.shape[1] - 2
            row_max = np.empty(nx, dtype=np.float64)
            for j in range(my + 2):
                buf_b[0, j] = psi[0, j]
                buf_b[nx + 1, j] = psi[nx + 1, j]
            for i in range(1, nx + 1):
                buf_b[i, 0] = psi[i, 0]
                buf_b[i, my + 1] = psi[i, my + 1]
            src = psi
            dst = buf_b
            count = 0
            difference = 1.0
            while difference > tol:
                if count >= max_iters:
                    break
                for i in loop_range(1, nx + 1):
                    maximum = 0.0
                    for j in range(1, my + 1):
                        val = kappa_a * (
                            dxx * omega[i, j] * dm2[i, j]
                            + src[i + 1, j]
                            + src[i - 1, j]
                            + kappa2 * (src[i, j + 1] + src[i, j - 1])
                        )
                        dst[i, j] = val
                        delta = abs(val - src[i, j])
                        if delta > maximum:
                            maximum = delta
                    row_max[i - 1] = maximum
                m = 0.0
                for i in range(nx):
                    if row_max[i] > m:
                        m = row_max[i]
                difference = m
                src, dst = dst, src
                count += 1
            if difference > tol:
                raise RuntimeError("stream-function solve did not converge")
            return src, dst, count

        return _jacobi

    # not p1 and not p2, p4=False
    @njit(**opts)
    def _jacobi(psi, buf_b, omega, dm2, rhs, dxx, kappa2, kappa_a, c_x, c_y, tol, max_iters):
        nx = psi.shape[0] - 2
        my = psi.shape[1] - 2
        row_max = np.empty(nx, dtype=np.float64)
        count = 0
        difference = 1.0
        while difference > tol:
            if count >= max_iters:
                break
            for i in loop_range(nx + 2):
                for j in range(my + 2):
                    buf_b[i, j] = psi[i, j]
            for i in loop_range(1, nx + 1):
                maximum = 0.0
                for j in range(1, my + 1):
                    val = kappa_a * (
                        dxx * omega[i, j] * dm2[i, j]
                        + buf_b[i + 1, j]
                        + buf_b[i - 1, j]
                        + kappa2 * (buf_b[i, j + 1] + buf_b[i, j - 1])
                    )
                    psi[i, j] = val
                    delta = abs(val - buf_b[i, j])
                    if delta > maximum:
                        maximum = delta
                row_max[i - 1] = maximum
            m = 0.0
            for i in range(nx):
                if row_max[i] > m:
                    m = row_max[i]
            difference = m
            count += 1
        if difference > tol:
            raise RuntimeError("stream-function solve did not converge")
        return psi, buf_b, count

    return _jacobi


@lru_cache(maxsize=4)
def _make_boundaries_kernel(p1: bool, p4: bool) -> Any:
    from numba import njit

    opts = _njit_opts(p4, False)

    @njit(**opts)
    def _boundaries(
        omega,
        psi,
        u,
        v,
        x,
        y,
        dm,
        dm2,
        jet_psi_coeff,
        sqrt_x2_plus_1,
        inv_2dyy_dm2_lower,
        inv_dx2_dm2_lower,
        upper_psi,
        upper_u,
        upper_v,
        left_psi,
        left_u,
        left_v,
        right_psi,
        right_u,
        right_v,
        nx,
        my,
        timestep,
        dt,
        boundary_layers,
        circulation,
        ia,
        ib,
        has_jet,
        jet_amplitude,
        jet_frequency,
        dx,
        dx2,
        dyy,
    ):
        frequency_factor = np.sin(2.0 * FORTRAN_PI * jet_frequency * timestep * dt)
        amewa = (ia - ((nx + 1) // 2 + 1)) * dx
        bl_end = boundary_layers
        if bl_end < 1:
            bl_end = 1
        elif bl_end > my + 1:
            bl_end = my + 1

        if p4:
            if p1:
                for p in range(nx + 2):
                    p0 = jet_psi_coeff[p] * frequency_factor
                    psi[p, 0] = p0
                    omega[p, 0] = (
                        (7.0 * p0 - 8.0 * psi[p, 1] + psi[p, 2])
                        * inv_2dyy_dm2_lower[p]
                    )
                    u[p, 0] = 0.0
                    omega[p, my + 1] = 0.0
                    psi[p, my + 1] = upper_psi[p]
                    u[p, my + 1] = upper_u[p]
                    v[p, my + 1] = upper_v[p]
            else:
                inv_2dyy = 1.0 / (2.0 * dyy)
                base_prim = -0.5 * amewa * np.sqrt(amewa * amewa + 1.0) - 0.5 * np.sinh(amewa)
                y_top_m1 = y[my + 1] - 1.0
                if has_jet:
                    for p in range(0, ia - 1):
                        psi[p, 0] = 0.0
                    for p in range(ia - 1, ib):
                        xp = x[p]
                        prim = base_prim + 0.5 * xp * np.sqrt(xp * xp + 1.0) + 0.5 * np.sinh(xp)
                        psi[p, 0] = -jet_amplitude * prim * frequency_factor
                    end_psi = psi[ib - 1, 0]
                    for p in range(ib, nx + 2):
                        psi[p, 0] = end_psi
                else:
                    for p in range(nx + 2):
                        psi[p, 0] = 0.0
                for p in range(nx + 2):
                    omega[p, 0] = (
                        (7.0 * psi[p, 0] - 8.0 * psi[p, 1] + psi[p, 2])
                        * inv_2dyy
                        / dm2[p, 0]
                    )
                    u[p, 0] = 0.0
                    omega[p, my + 1] = 0.0
                    xc = x[p] + circulation
                    psi[p, my + 1] = xc * y_top_m1
                    u[p, my + 1] = xc / dm[p, my + 1]
                    v[p, my + 1] = -y_top_m1 / dm[p, my + 1]

            if has_jet:
                jet_v = jet_amplitude * frequency_factor
                for p in range(0, ia - 2):
                    v[p, 0] = 0.0
                for p in range(ia - 2, ib + 1):
                    v[p, 0] = jet_v if (ia - 1 < p < ib - 1) else 0.0
                    if p1:
                        omega[p, 0] += (
                            v[p + 1, 0] * sqrt_x2_plus_1[p + 1]
                            - v[p - 1, 0] * sqrt_x2_plus_1[p - 1]
                        ) * inv_dx2_dm2_lower[p]
                    else:
                        omega[p, 0] += (
                            v[p + 1, 0] * np.sqrt(x[p + 1] * x[p + 1] + 1.0)
                            - v[p - 1, 0] * np.sqrt(x[p - 1] * x[p - 1] + 1.0)
                        ) / dx2 / dm2[p, 0]
                for p in range(ib + 1, nx + 2):
                    v[p, 0] = 0.0
            else:
                for p in range(nx + 2):
                    v[p, 0] = 0.0

            for j in range(1, bl_end):
                omega[0, j] = omega[1, j]
                psi[0, j] = psi[1, j]
                u[0, j] = u[1, j]
                v[0, j] = v[1, j]
                omega[nx + 1, j] = omega[nx, j]
                psi[nx + 1, j] = psi[nx, j]
                u[nx + 1, j] = u[nx, j]
                v[nx + 1, j] = v[nx, j]
            if p1:
                for j in range(bl_end, my + 1):
                    jj = j - 1
                    omega[0, j] = 0.0
                    psi[0, j] = left_psi[jj]
                    u[0, j] = left_u[jj]
                    v[0, j] = left_v[jj]
                    omega[nx + 1, j] = 0.0
                    psi[nx + 1, j] = right_psi[jj]
                    u[nx + 1, j] = right_u[jj]
                    v[nx + 1, j] = right_v[jj]
            else:
                x0_c = x[0] + circulation
                xn_c = x[nx + 1] + circulation
                for j in range(bl_end, my + 1):
                    ym1 = y[j] - 1.0
                    omega[0, j] = 0.0
                    psi[0, j] = x0_c * ym1
                    u[0, j] = x0_c / dm[0, j]
                    v[0, j] = -ym1 / dm[0, j]
                    omega[nx + 1, j] = 0.0
                    psi[nx + 1, j] = xn_c * ym1
                    u[nx + 1, j] = xn_c / dm[nx + 1, j]
                    v[nx + 1, j] = -ym1 / dm[nx + 1, j]
        else:
            for p in range(nx + 2):
                fortran_i = p + 1
                if p1:
                    psi[p, 0] = jet_psi_coeff[p] * frequency_factor
                    omega[p, 0] = (
                        (7.0 * psi[p, 0] - 8.0 * psi[p, 1] + psi[p, 2])
                        * inv_2dyy_dm2_lower[p]
                    )
                else:
                    psi[p, 0] = 0.0
                    if ia <= fortran_i <= ib:
                        xp = x[p]
                        primitive = (
                            -0.5 * amewa * np.sqrt(amewa * amewa + 1.0)
                            - 0.5 * np.sinh(amewa)
                            + 0.5 * xp * np.sqrt(xp * xp + 1.0)
                            + 0.5 * np.sinh(xp)
                        )
                        psi[p, 0] = -jet_amplitude * primitive * frequency_factor
                    if fortran_i > ib:
                        psi[p, 0] = psi[ib - 1, 0]
                    omega[p, 0] = (
                        (7.0 * psi[p, 0] - 8.0 * psi[p, 1] + psi[p, 2])
                        / (2.0 * dyy)
                        / dm2[p, 0]
                    )
                u[p, 0] = 0.0
                v[p, 0] = 0.0
                if ia < fortran_i < ib:
                    v[p, 0] = jet_amplitude * frequency_factor
                if ia - 1 <= fortran_i <= ib + 1:
                    if p1:
                        omega[p, 0] += (
                            v[p + 1, 0] * sqrt_x2_plus_1[p + 1]
                            - v[p - 1, 0] * sqrt_x2_plus_1[p - 1]
                        ) * inv_dx2_dm2_lower[p]
                    else:
                        omega[p, 0] += (
                            v[p + 1, 0] * np.sqrt(x[p + 1] * x[p + 1] + 1.0)
                            - v[p - 1, 0] * np.sqrt(x[p - 1] * x[p - 1] + 1.0)
                        ) / dx2 / dm2[p, 0]
                omega[p, my + 1] = 0.0
                if p1:
                    psi[p, my + 1] = upper_psi[p]
                    u[p, my + 1] = upper_u[p]
                    v[p, my + 1] = upper_v[p]
                else:
                    psi[p, my + 1] = (x[p] + circulation) * (y[my + 1] - 1.0)
                    u[p, my + 1] = (x[p] + circulation) / dm[p, my + 1]
                    v[p, my + 1] = -(y[my + 1] - 1.0) / dm[p, my + 1]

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
                    omega[0, j] = 0.0
                    omega[nx + 1, j] = 0.0
                    if p1:
                        jj = j - 1
                        psi[0, j] = left_psi[jj]
                        u[0, j] = left_u[jj]
                        v[0, j] = left_v[jj]
                        psi[nx + 1, j] = right_psi[jj]
                        u[nx + 1, j] = right_u[jj]
                        v[nx + 1, j] = right_v[jj]
                    else:
                        psi[0, j] = (x[0] + circulation) * (y[j] - 1.0)
                        u[0, j] = (x[0] + circulation) / dm[0, j]
                        v[0, j] = -(y[j] - 1.0) / dm[0, j]
                        psi[nx + 1, j] = (x[nx + 1] + circulation) * (y[j] - 1.0)
                        u[nx + 1, j] = (x[nx + 1] + circulation) / dm[nx + 1, j]
                        v[nx + 1, j] = -(y[j] - 1.0) / dm[nx + 1, j]

    return _boundaries


@lru_cache(maxsize=8)
def _make_uv_kernel(p1: bool, p4: bool, p5: bool) -> Any:
    from numba import njit, prange

    loop_range = prange if p5 else range
    opts = _njit_opts(p4, p5)

    if p1 and p4:

        @njit(**opts)
        def _uv(psi, u, v, dm, inv_dy2_dm, neg_inv_dx2_dm, dx2, dy2):
            nx = psi.shape[0] - 2
            my = psi.shape[1] - 2
            for i in loop_range(1, nx + 1):
                p_c = psi[i]
                p_p = psi[i + 1]
                p_m = psi[i - 1]
                u_c = u[i]
                v_c = v[i]
                idy = inv_dy2_dm[i]
                nidx = neg_inv_dx2_dm[i]
                for j in range(1, my + 1):
                    u_c[j] = (p_c[j + 1] - p_c[j - 1]) * idy[j]
                    v_c[j] = (p_p[j] - p_m[j]) * nidx[j]

        return _uv

    if p1:

        @njit(**opts)
        def _uv(psi, u, v, dm, inv_dy2_dm, neg_inv_dx2_dm, dx2, dy2):
            nx = psi.shape[0] - 2
            my = psi.shape[1] - 2
            for i in loop_range(1, nx + 1):
                for j in range(1, my + 1):
                    u[i, j] = (psi[i, j + 1] - psi[i, j - 1]) * inv_dy2_dm[i, j]
                    v[i, j] = (psi[i + 1, j] - psi[i - 1, j]) * neg_inv_dx2_dm[i, j]

        return _uv

    @njit(**opts)
    def _uv(psi, u, v, dm, inv_dy2_dm, neg_inv_dx2_dm, dx2, dy2):
        nx = psi.shape[0] - 2
        my = psi.shape[1] - 2
        for i in loop_range(1, nx + 1):
            for j in range(1, my + 1):
                d_ij = dm[i, j]
                u[i, j] = (psi[i, j + 1] - psi[i, j - 1]) / dy2 / d_ij
                v[i, j] = -(psi[i + 1, j] - psi[i - 1, j]) / dx2 / d_ij

    return _uv


@lru_cache(maxsize=2)
def _make_residual_kernel(p4: bool) -> Any:
    from numba import njit

    @njit(**_njit_opts(False, False))
    def _residual(psi, omega, dm2, dxx, kappa2):
        nx = psi.shape[0] - 2
        my = psi.shape[1] - 2
        max_res = 0.0
        two_one_k2 = 2.0 * (1.0 + kappa2)
        for i in range(1, nx + 1):
            for j in range(1, my + 1):
                lap = (
                    psi[i + 1, j]
                    + psi[i - 1, j]
                    + kappa2 * (psi[i, j + 1] + psi[i, j - 1])
                    - two_one_k2 * psi[i, j]
                )
                rhs_val = -dxx * omega[i, j] * dm2[i, j]
                r = abs(lap - rhs_val)
                if r > max_res:
                    max_res = r
        return max_res

    return _residual


@lru_cache(maxsize=16)
def _get_numba_kernel(p1: bool, p2: bool, p4: bool, p5: bool) -> Any:
    """Compile and cache the specialized Numba timestep driver for (P1, P2, P4, P5)."""
    from numba import njit

    omega_fn = _make_omega_kernel(p1, p4, p5)
    rhs_fn = _make_rhs_kernel(p4, p5)
    jacobi_fn = _make_jacobi_kernel(p1, p2, p4, p5)
    boundaries_fn = _make_boundaries_kernel(p1, p4)
    uv_fn = _make_uv_kernel(p1, p4, p5)
    residual_fn = _make_residual_kernel(p4)

    @njit(**_njit_opts(p4, False))
    def _driver(
        omega,
        psi,
        u,
        v,
        x,
        y,
        dm,
        dm2,
        inv_dm2,
        one_minus_alpha_inv_dm2,
        inv_dy2_dm,
        neg_inv_dx2_dm,
        cx2_dm,
        cy2_dm,
        rhs_coeff,
        jet_psi_coeff,
        sqrt_x2_plus_1,
        inv_2dyy_dm2_lower,
        inv_dx2_dm2_lower,
        upper_psi,
        upper_u,
        upper_v,
        left_psi,
        left_u,
        left_v,
        right_psi,
        right_u,
        right_v,
        nx,
        my,
        steps,
        dt,
        tolerance,
        boundary_layers,
        circulation,
        ia,
        ib,
        has_jet,
        jet_amplitude,
        jet_frequency,
        dx,
        dx2,
        dy2,
        dxx,
        dyy,
        kappa2,
        kappa_a,
        c_x,
        c_y,
        cx2,
        cy2,
        alpha_x,
        alpha_y,
        alpha,
        max_psi_iterations,
        measure_final_residual,
    ):
        old_omega = np.empty_like(omega)
        buf_b = np.empty_like(psi)
        if p1 and p2:
            rhs = np.empty((nx + 2, my + 2), dtype=np.float64)
        else:
            rhs = np.empty((1, 1), dtype=np.float64)

        psi_iterations_total = 0
        final_residual = 0.0

        for timestep in range(1, steps + 1):
            if p2:
                old_omega, omega = omega, old_omega
            else:
                old_omega[:, :] = omega

            omega_fn(
                omega,
                old_omega,
                u,
                v,
                dm,
                dm2,
                inv_dm2,
                one_minus_alpha_inv_dm2,
                cx2_dm,
                cy2_dm,
                cx2,
                cy2,
                alpha_x,
                alpha_y,
                alpha,
            )

            if p1:
                if not p2:
                    rhs = np.empty((nx + 2, my + 2), dtype=np.float64)
                rhs_fn(rhs, omega, rhs_coeff)

            psi, buf_b, count = jacobi_fn(
                psi,
                buf_b,
                omega,
                dm2,
                rhs,
                dxx,
                kappa2,
                kappa_a,
                c_x,
                c_y,
                tolerance,
                max_psi_iterations,
            )
            psi_iterations_total += count

            if measure_final_residual and timestep == steps:
                final_residual = residual_fn(psi, omega, dm2, dxx, kappa2)

            boundaries_fn(
                omega,
                psi,
                u,
                v,
                x,
                y,
                dm,
                dm2,
                jet_psi_coeff,
                sqrt_x2_plus_1,
                inv_2dyy_dm2_lower,
                inv_dx2_dm2_lower,
                upper_psi,
                upper_u,
                upper_v,
                left_psi,
                left_u,
                left_v,
                right_psi,
                right_u,
                right_v,
                nx,
                my,
                timestep,
                dt,
                boundary_layers,
                circulation,
                ia,
                ib,
                has_jet,
                jet_amplitude,
                jet_frequency,
                dx,
                dx2,
                dyy,
            )

            uv_fn(psi, u, v, dm, inv_dy2_dm, neg_inv_dx2_dm, dx2, dy2)

        return omega, psi, u, v, psi_iterations_total, final_residual

    return _driver


_DUMMY_2D = np.empty((1, 1), dtype=np.float64)
_DUMMY_1D = np.empty(1, dtype=np.float64)


def _run_numba_std(
    config: SimulationConfig,
    steps: int,
    flags: StdFlags,
    state: FlowState,
    *,
    measure_final_residual: bool = True,
) -> StdRunResult:
    grid = make_grid(config)
    pre = make_precomputed_grid(config) if flags.p1 else None
    ia = config.jet_start if config.jet_start is not None else config.nx + 4
    ib = config.jet_end if config.jet_end is not None else config.nx + 4
    has_jet = config.jet_start is not None and config.jet_end is not None

    kernel = _get_numba_kernel(flags.p1, flags.p2, flags.p4, flags.p5)
    omega, psi, u, v, psi_iters, final_res = kernel(
        state.omega,
        state.psi,
        state.u,
        state.v,
        grid.x,
        grid.y,
        grid.dm,
        grid.dm2,
        pre.inv_dm2 if pre is not None else _DUMMY_2D,
        pre.one_minus_alpha_inv_dm2 if pre is not None else _DUMMY_2D,
        pre.inv_dy2_dm if pre is not None else _DUMMY_2D,
        pre.neg_inv_dx2_dm if pre is not None else _DUMMY_2D,
        pre.cx2_dm if pre is not None else _DUMMY_2D,
        pre.cy2_dm if pre is not None else _DUMMY_2D,
        pre.rhs_coeff if pre is not None else _DUMMY_2D,
        pre.jet_psi_coeff if pre is not None else _DUMMY_1D,
        pre.sqrt_x2_plus_1 if pre is not None else _DUMMY_1D,
        pre.inv_2dyy_dm2_lower if pre is not None else _DUMMY_1D,
        pre.inv_dx2_dm2_lower if pre is not None else _DUMMY_1D,
        pre.upper_psi if pre is not None else _DUMMY_1D,
        pre.upper_u if pre is not None else _DUMMY_1D,
        pre.upper_v if pre is not None else _DUMMY_1D,
        pre.left_psi if pre is not None else _DUMMY_1D,
        pre.left_u if pre is not None else _DUMMY_1D,
        pre.left_v if pre is not None else _DUMMY_1D,
        pre.right_psi if pre is not None else _DUMMY_1D,
        pre.right_u if pre is not None else _DUMMY_1D,
        pre.right_v if pre is not None else _DUMMY_1D,
        config.nx,
        config.my,
        steps,
        config.dt,
        config.tolerance,
        config.boundary_layers,
        config.circulation,
        ia,
        ib,
        has_jet,
        config.jet_amplitude,
        config.jet_frequency,
        grid.dx,
        grid.dx2,
        grid.dy2,
        grid.dxx,
        grid.dyy,
        grid.kappa2,
        grid.kappa_a,
        pre.c_x if pre is not None else grid.kappa_a,
        pre.c_y if pre is not None else grid.kappa_a * grid.kappa2,
        grid.cx2,
        grid.cy2,
        grid.alpha_x,
        grid.alpha_y,
        grid.alpha,
        config.max_psi_iterations,
        measure_final_residual,
    )
    return StdRunResult(
        state=FlowState(omega, psi, u, v),
        psi_iterations_total=int(psi_iters),
        final_poisson_residual=float(final_res),
    )


def run_python_std(
    config: SimulationConfig,
    steps: int,
    flags: StdFlags,
    state: FlowState | None = None,
    *,
    in_place: bool = False,
    numpy_threads: int = DEFAULT_NUMPY_THREADS,
    measure_final_residual: bool = True,
) -> StdRunResult:
    """Run the Phase-1 Python standard optimization solver for any of the 32 flag combinations."""
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    work_state = initial_state(config) if state is None else (state if in_place else state.copy())
    if flags.p3:
        return _run_numba_std(
            config,
            steps,
            flags,
            work_state,
            measure_final_residual=measure_final_residual,
        )
    return _run_numpy_std(
        config,
        steps,
        flags,
        work_state,
        numpy_threads=numpy_threads,
        measure_final_residual=measure_final_residual,
    )

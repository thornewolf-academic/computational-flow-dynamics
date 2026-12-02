"""Parabolic-flow solver with a Fortran-compatible NumPy reference backend.

The numerical scheme and operation ordering in :func:`run_numpy` mirror
``FortranExperiments/PFI95OMPL_fast.f90``.  Jet indices intentionally remain
1-based because they are physical input parameters in the original program.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np


Backend = Literal["numpy", "numba", "jax", "mlx"]
FORTRAN_PI = 3.14159265358979


@dataclass(frozen=True)
class SimulationConfig:
    nx: int = 199
    my: int = 399
    reynolds: float = 1600.0
    circulation: float = 1.5
    dt: float = 0.00035
    tolerance: float = 1.0e-5
    boundary_layers: int = 20
    jet_start: int | None = None
    jet_end: int | None = None
    jet_amplitude: float = 0.0
    jet_frequency: float = 0.0
    xmin: float = -20.0
    xmax: float = 20.0
    ymin: float = 1.0
    ymax: float = 11.0
    max_psi_iterations: int = 1_000_000

    def __post_init__(self) -> None:
        if self.nx < 2 or self.my < 2:
            raise ValueError("nx and my must both be at least 2")
        if self.reynolds <= 0 or self.dt <= 0 or self.tolerance <= 0:
            raise ValueError("reynolds, dt, and tolerance must be positive")
        if (self.jet_start is None) != (self.jet_end is None):
            raise ValueError("jet_start and jet_end must be supplied together")
        if self.jet_start is not None:
            if not (3 <= self.jet_start < self.jet_end <= self.nx):
                raise ValueError(
                    "jet indices are 1-based and must leave room for the wall-vorticity stencil"
                )


@dataclass
class Grid:
    x: np.ndarray
    y: np.ndarray
    dm: np.ndarray
    dm2: np.ndarray
    dx: float
    dy: float
    dx2: float
    dy2: float
    dxx: float
    dyy: float
    kappa2: float
    kappa_a: float
    cx2: float
    cy2: float
    alpha_x: float
    alpha_y: float
    alpha: float


@dataclass
class FlowState:
    omega: np.ndarray
    psi: np.ndarray
    u: np.ndarray
    v: np.ndarray

    def copy(self) -> "FlowState":
        return FlowState(*(array.copy() for array in (self.omega, self.psi, self.u, self.v)))


@dataclass(frozen=True)
class StepDiagnostics:
    timestep: int
    psi_iterations: int
    omega_tolerance: float
    psi_tolerance: float


def _fortran_linspace(start: float, stop: float, count: int) -> tuple[np.ndarray, float]:
    """Reproduce the original Fortran LINSPACE arithmetic."""
    spacing = abs(stop - start) / (count - 1)
    values = np.empty(count, dtype=np.float64)
    values[0], values[-1] = start, stop
    values[1:-1] = start + spacing * np.arange(1, count - 1, dtype=np.float64)
    return values, spacing


@lru_cache(maxsize=32)
def make_grid(config: SimulationConfig) -> Grid:
    x, dx = _fortran_linspace(config.xmin, config.xmax, config.nx + 2)
    y, dy = _fortran_linspace(config.ymin, config.ymax, config.my + 2)
    xv = x[:, None]
    yv = y[None, :]
    dm2 = xv * xv + yv * yv
    dm = np.sqrt(dm2)
    dxx, dyy = dx * dx, dy * dy
    kappa2 = (dx / dy) ** 2
    alpha_x = config.dt / (dxx * config.reynolds)
    alpha_y = config.dt / (dyy * config.reynolds)
    return Grid(
        x=x,
        y=y,
        dm=dm,
        dm2=dm2,
        dx=dx,
        dy=dy,
        dx2=2.0 * dx,
        dy2=2.0 * dy,
        dxx=dxx,
        dyy=dyy,
        kappa2=kappa2,
        kappa_a=1.0 / (2.0 * (1.0 + kappa2)),
        cx2=0.5 * config.dt / dx,
        cy2=0.5 * config.dt / dy,
        alpha_x=alpha_x,
        alpha_y=alpha_y,
        alpha=2.0 * alpha_x + 2.0 * alpha_y,
    )


def initial_state(config: SimulationConfig) -> FlowState:
    """Create initial fields using the same loop domains as Fortran."""
    grid = make_grid(config)
    xv, yv = grid.x[:, None], grid.y[None, :]
    v = np.broadcast_to(-(yv - 1.0) / grid.dm, grid.dm.shape).copy()
    u = np.zeros_like(grid.dm)
    u[:, 1:] = (xv + config.circulation) / grid.dm[:, 1:]
    psi = np.broadcast_to((xv + config.circulation) * (yv - 1.0), grid.dm.shape).copy()
    omega = np.zeros_like(psi)
    omega[:, 0] = (
        (7.0 * psi[:, 0] - 8.0 * psi[:, 1] + psi[:, 2])
        / (2.0 * grid.dyy)
        / grid.dm2[:, 0]
    )
    return FlowState(omega, psi, u, v)


def _omega_numpy(state: FlowState, old_omega: np.ndarray, grid: Grid) -> None:
    s = np.s_[1:-1, 1:-1]
    state.omega[s] = (
        old_omega[s] * (1.0 - grid.alpha / grid.dm2[s])
        + old_omega[2:, 1:-1]
        * (-grid.cx2 * state.u[2:, 1:-1] * grid.dm[2:, 1:-1] + grid.alpha_x)
        / grid.dm2[s]
        + old_omega[:-2, 1:-1]
        * (grid.cx2 * state.u[:-2, 1:-1] * grid.dm[:-2, 1:-1] + grid.alpha_x)
        / grid.dm2[s]
        + old_omega[1:-1, 2:]
        * (-grid.cy2 * state.v[1:-1, 2:] * grid.dm[1:-1, 2:] + grid.alpha_y)
        / grid.dm2[s]
        + old_omega[1:-1, :-2]
        * (grid.cy2 * state.v[1:-1, :-2] * grid.dm[1:-1, :-2] + grid.alpha_y)
        / grid.dm2[s]
    )


def _psi_numpy(
    state: FlowState, config: SimulationConfig, grid: Grid, fixed_iterations: int | None
) -> int:
    difference = 1.0
    count = 0
    while (count < fixed_iterations) if fixed_iterations is not None else (difference > config.tolerance):
        if count >= config.max_psi_iterations:
            raise RuntimeError("stream-function solve did not converge")
        old = state.psi.copy()
        state.psi[1:-1, 1:-1] = grid.kappa_a * (
            grid.dxx * state.omega[1:-1, 1:-1] * grid.dm2[1:-1, 1:-1]
            + old[2:, 1:-1]
            + old[:-2, 1:-1]
            + grid.kappa2 * (old[1:-1, 2:] + old[1:-1, :-2])
        )
        difference = float(np.max(np.abs(state.psi - old)))
        count += 1
    return count


def _boundaries_numpy(state: FlowState, config: SimulationConfig, grid: Grid, timestep: int) -> None:
    # The original time loop increments k before applying the jet boundary.
    t = timestep * config.dt
    ia = config.jet_start if config.jet_start is not None else config.nx + 4
    ib = config.jet_end if config.jet_end is not None else config.nx + 4
    frequency_factor = np.sin(2.0 * FORTRAN_PI * config.jet_frequency * t)
    amewa = (ia - ((config.nx + 1) // 2 + 1)) * grid.dx

    # Keep this loop ordered.  The Fortran jet correction reads v(i+1,1)
    # before that next point is updated, so vectorizing it changes its result.
    for p in range(config.nx + 2):
        fortran_i = p + 1
        state.psi[p, 0] = 0.0
        if ia <= fortran_i <= ib:
            xp = grid.x[p]
            primitive = (
                -0.5 * amewa * np.sqrt(amewa * amewa + 1.0)
                - 0.5 * np.sinh(amewa)
                + 0.5 * xp * np.sqrt(xp * xp + 1.0)
                + 0.5 * np.sinh(xp)
            )
            state.psi[p, 0] = -config.jet_amplitude * primitive * frequency_factor
        if fortran_i > ib:
            state.psi[p, 0] = state.psi[ib - 1, 0]

        state.omega[p, 0] = (
            (7.0 * state.psi[p, 0] - 8.0 * state.psi[p, 1] + state.psi[p, 2])
            / (2.0 * grid.dyy)
            / grid.dm2[p, 0]
        )
        state.u[p, 0] = 0.0
        state.v[p, 0] = 0.0
        if ia < fortran_i < ib:
            state.v[p, 0] = config.jet_amplitude * frequency_factor
        if ia - 1 <= fortran_i <= ib + 1:
            state.omega[p, 0] += (
                state.v[p + 1, 0] * np.sqrt(grid.x[p + 1] ** 2 + 1.0)
                - state.v[p - 1, 0] * np.sqrt(grid.x[p - 1] ** 2 + 1.0)
            ) / grid.dx2 / grid.dm2[p, 0]

        state.omega[p, -1] = 0.0
        state.psi[p, -1] = (grid.x[p] + config.circulation) * (grid.y[-1] - 1.0)
        state.u[p, -1] = (grid.x[p] + config.circulation) / grid.dm[p, -1]
        state.v[p, -1] = -(grid.y[-1] - 1.0) / grid.dm[p, -1]

    # Fortran j=2:My+1 and j>IBL; q is the zero-based Python index.
    q = np.arange(1, config.my + 1)
    low = q + 1 <= config.boundary_layers
    for i, neighbor in ((0, 1), (-1, -2)):
        state.omega[i, q] = np.where(low, state.omega[neighbor, q], 0.0)
        state.psi[i, q] = np.where(
            low,
            state.psi[neighbor, q],
            (grid.x[i] + config.circulation) * (grid.y[q] - 1.0),
        )
        state.u[i, q] = np.where(
            low, state.u[neighbor, q], (grid.x[i] + config.circulation) / grid.dm[i, q]
        )
        state.v[i, q] = np.where(low, state.v[neighbor, q], -(grid.y[q] - 1.0) / grid.dm[i, q])

    state.u[1:-1, 1:-1] = (
        (state.psi[1:-1, 2:] - state.psi[1:-1, :-2]) / grid.dy2 / grid.dm[1:-1, 1:-1]
    )
    state.v[1:-1, 1:-1] = -(
        (state.psi[2:, 1:-1] - state.psi[:-2, 1:-1]) / grid.dx2 / grid.dm[1:-1, 1:-1]
    )


def run_numpy(
    config: SimulationConfig,
    steps: int,
    state: FlowState | None = None,
    *,
    fixed_psi_iterations: int | None = None,
) -> tuple[FlowState, list[StepDiagnostics]]:
    """Run the operation-ordered float64 reference implementation."""
    if steps < 0 or (fixed_psi_iterations is not None and fixed_psi_iterations < 1):
        raise ValueError("steps must be nonnegative and fixed_psi_iterations must be positive")
    grid = make_grid(config)
    state = initial_state(config) if state is None else state.copy()
    diagnostics: list[StepDiagnostics] = []
    for timestep in range(1, steps + 1):
        old_omega, old_psi = state.omega.copy(), state.psi.copy()
        _omega_numpy(state, old_omega, grid)
        psi_iterations = _psi_numpy(state, config, grid, fixed_psi_iterations)
        _boundaries_numpy(state, config, grid, timestep)
        diagnostics.append(
            StepDiagnostics(
                timestep,
                psi_iterations,
                float(np.max(np.abs(state.omega - old_omega))),
                float(np.max(np.abs(state.psi - old_psi))),
            )
        )
    return state, diagnostics


def run_backend(
    backend: Backend,
    config: SimulationConfig,
    steps: int,
    state: FlowState | None = None,
    *,
    fixed_psi_iterations: int | None = None,
) -> FlowState:
    """Run one of the interchangeable solver backends."""
    if backend == "numpy":
        return run_numpy(config, steps, state, fixed_psi_iterations=fixed_psi_iterations)[0]
    if backend == "numba":
        from .pfi_numba import run_numba

        return run_numba(config, steps, state, fixed_psi_iterations=fixed_psi_iterations)
    if backend == "jax":
        from .pfi_jax import run_jax

        return run_jax(config, steps, state, fixed_psi_iterations=fixed_psi_iterations)
    if backend == "mlx":
        from .pfi_mlx import run_mlx

        return run_mlx(config, steps, state, fixed_psi_iterations=fixed_psi_iterations)
    raise ValueError(f"unknown backend: {backend}")


def maximum_field_error(actual: FlowState, expected: FlowState) -> dict[str, float]:
    return {
        name: float(np.max(np.abs(getattr(actual, name) - getattr(expected, name))))
        for name in ("omega", "psi", "u", "v")
    }

"""Whole-simulation Numba backend for the parabolic-flow solver."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from .pfi_solver import FORTRAN_PI, FlowState, SimulationConfig, initial_state, make_grid


@njit(cache=True, parallel=True)
def _run_kernel(
    omega,
    psi,
    u,
    v,
    x,
    y,
    dm,
    dm2,
    nx,
    my,
    steps,
    start_timestep,
    dt,
    tolerance,
    boundary_layers,
    circulation,
    ia,
    ib,
    jet_amplitude,
    jet_frequency,
    dx,
    dx2,
    dy2,
    dxx,
    dyy,
    kappa2,
    kappa_a,
    cx2,
    cy2,
    alpha_x,
    alpha_y,
    alpha,
    fixed_iterations,
    max_psi_iterations,
    old_omega,
    old_psi,
):
    row_difference = np.empty(nx)
    for local_timestep in range(1, steps + 1):
        timestep = start_timestep + local_timestep
        old_omega[:, :] = omega

        for i in prange(1, nx + 1):
            for j in range(1, my + 1):
                omega[i, j] = (
                    old_omega[i, j] * (1.0 - alpha / dm2[i, j])
                    + old_omega[i + 1, j]
                    * (-cx2 * u[i + 1, j] * dm[i + 1, j] + alpha_x)
                    / dm2[i, j]
                    + old_omega[i - 1, j]
                    * (cx2 * u[i - 1, j] * dm[i - 1, j] + alpha_x)
                    / dm2[i, j]
                    + old_omega[i, j + 1]
                    * (-cy2 * v[i, j + 1] * dm[i, j + 1] + alpha_y)
                    / dm2[i, j]
                    + old_omega[i, j - 1]
                    * (cy2 * v[i, j - 1] * dm[i, j - 1] + alpha_y)
                    / dm2[i, j]
                )

        difference = 1.0
        count = 0
        old_psi[:, :] = psi
        source = psi
        target = old_psi
        while (count < fixed_iterations) if fixed_iterations > 0 else (difference > tolerance):
            if count >= max_psi_iterations:
                raise RuntimeError("stream-function solve did not converge")
            for i in prange(1, nx + 1):
                maximum = 0.0
                for j in range(1, my + 1):
                    value = kappa_a * (
                        dxx * omega[i, j] * dm2[i, j]
                        + source[i + 1, j]
                        + source[i - 1, j]
                        + kappa2 * (source[i, j + 1] + source[i, j - 1])
                    )
                    target[i, j] = value
                    if fixed_iterations == 0:
                        delta = abs(value - source[i, j])
                        if delta > maximum:
                            maximum = delta
                row_difference[i - 1] = maximum
            if fixed_iterations == 0:
                difference = np.max(row_difference)
            source, target = target, source
            count += 1
        if count % 2 == 1:
            psi[:, :] = source

        frequency_factor = np.sin(2.0 * FORTRAN_PI * jet_frequency * timestep * dt)
        amewa = (ia - ((nx + 1) // 2 + 1)) * dx
        for p in range(nx + 2):
            fortran_i = p + 1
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
                (7.0 * psi[p, 0] - 8.0 * psi[p, 1] + psi[p, 2]) / (2.0 * dyy) / dm2[p, 0]
            )
            u[p, 0] = 0.0
            v[p, 0] = 0.0
            if ia < fortran_i < ib:
                v[p, 0] = jet_amplitude * frequency_factor
            if ia - 1 <= fortran_i <= ib + 1:
                omega[p, 0] += (
                    v[p + 1, 0] * np.sqrt(x[p + 1] * x[p + 1] + 1.0)
                    - v[p - 1, 0] * np.sqrt(x[p - 1] * x[p - 1] + 1.0)
                ) / dx2 / dm2[p, 0]

            omega[p, my + 1] = 0.0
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
                psi[0, j] = (x[0] + circulation) * (y[j] - 1.0)
                u[0, j] = (x[0] + circulation) / dm[0, j]
                v[0, j] = -(y[j] - 1.0) / dm[0, j]
                omega[nx + 1, j] = 0.0
                psi[nx + 1, j] = (x[nx + 1] + circulation) * (y[j] - 1.0)
                u[nx + 1, j] = (x[nx + 1] + circulation) / dm[nx + 1, j]
                v[nx + 1, j] = -(y[j] - 1.0) / dm[nx + 1, j]

        for i in prange(1, nx + 1):
            for j in range(1, my + 1):
                u[i, j] = (psi[i, j + 1] - psi[i, j - 1]) / dy2 / dm[i, j]
                v[i, j] = -(psi[i + 1, j] - psi[i - 1, j]) / dx2 / dm[i, j]
    return omega, psi, u, v


def run_numba(
    config: SimulationConfig,
    steps: int,
    state: FlowState | None = None,
    *,
    fixed_psi_iterations: int | None = None,
    start_timestep: int = 0,
    in_place: bool = False,
    scratch: tuple[np.ndarray, np.ndarray] | None = None,
) -> FlowState:
    grid = make_grid(config)
    state = initial_state(config) if state is None else (state if in_place else state.copy())
    old_omega, old_psi = scratch or (
        np.empty_like(state.omega),
        np.empty_like(state.psi),
    )
    ia = config.jet_start if config.jet_start is not None else config.nx + 4
    ib = config.jet_end if config.jet_end is not None else config.nx + 4
    arrays = _run_kernel(
        state.omega,
        state.psi,
        state.u,
        state.v,
        grid.x,
        grid.y,
        grid.dm,
        grid.dm2,
        config.nx,
        config.my,
        steps,
        start_timestep,
        config.dt,
        config.tolerance,
        config.boundary_layers,
        config.circulation,
        ia,
        ib,
        config.jet_amplitude,
        config.jet_frequency,
        grid.dx,
        grid.dx2,
        grid.dy2,
        grid.dxx,
        grid.dyy,
        grid.kappa2,
        grid.kappa_a,
        grid.cx2,
        grid.cy2,
        grid.alpha_x,
        grid.alpha_y,
        grid.alpha,
        fixed_psi_iterations or 0,
        config.max_psi_iterations,
        old_omega,
        old_psi,
    )
    return FlowState(*arrays)

"""XLA-compiled JAX backend for the parabolic-flow solver."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .pfi_solver import FORTRAN_PI, FlowState, SimulationConfig, initial_state, make_grid


@lru_cache(maxsize=32)
def _runner(config: SimulationConfig, steps: int, fixed_iterations: int):
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax import lax

    grid = make_grid(config)
    x, y = jnp.asarray(grid.x), jnp.asarray(grid.y)
    dm, dm2 = jnp.asarray(grid.dm), jnp.asarray(grid.dm2)
    ia = config.jet_start if config.jet_start is not None else config.nx + 4
    ib = config.jet_end if config.jet_end is not None else config.nx + 4
    q = jnp.arange(1, config.my + 1)
    low = q + 1 <= config.boundary_layers

    def jacobi_once(_, psi_omega):
        psi, omega = psi_omega
        interior = grid.kappa_a * (
            grid.dxx * omega[1:-1, 1:-1] * dm2[1:-1, 1:-1]
            + psi[2:, 1:-1]
            + psi[:-2, 1:-1]
            + grid.kappa2 * (psi[1:-1, 2:] + psi[1:-1, :-2])
        )
        return psi.at[1:-1, 1:-1].set(interior), omega

    def solve_psi(psi, omega):
        if fixed_iterations:
            return lax.fori_loop(0, fixed_iterations, jacobi_once, (psi, omega))[0]

        def condition(carry):
            _, count, difference = carry
            return (difference > config.tolerance) & (count < config.max_psi_iterations)

        def body(carry):
            old, count, _ = carry
            new = jacobi_once(0, (old, omega))[0]
            return new, count + 1, jnp.max(jnp.abs(new - old))

        return lax.while_loop(condition, body, (psi, 0, jnp.asarray(1.0)))[0]

    def lower_point(p, fields_factor):
        omega, psi, u, v, factor, amewa = fields_factor
        fi = p + 1

        def jet_value(_):
            xp = x[p]
            primitive = (
                -0.5 * amewa * jnp.sqrt(amewa * amewa + 1.0)
                - 0.5 * jnp.sinh(amewa)
                + 0.5 * xp * jnp.sqrt(xp * xp + 1.0)
                + 0.5 * jnp.sinh(xp)
            )
            return -config.jet_amplitude * primitive * factor

        value = lax.cond((fi >= ia) & (fi <= ib), jet_value, lambda _: jnp.asarray(0.0), None)
        end_index = min(ib - 1, config.nx + 1)
        value = lax.cond(fi > ib, lambda _: psi[end_index, 0], lambda _: value, None)
        psi = psi.at[p, 0].set(value)
        wall_omega = (7.0 * value - 8.0 * psi[p, 1] + psi[p, 2]) / (2.0 * grid.dyy) / dm2[p, 0]
        u = u.at[p, 0].set(0.0)
        wall_v = lax.cond(
            (fi > ia) & (fi < ib),
            lambda _: jnp.asarray(config.jet_amplitude) * factor,
            lambda _: jnp.asarray(0.0),
            None,
        )
        v = v.at[p, 0].set(wall_v)

        def corrected(value):
            return value + (
                v[p + 1, 0] * jnp.sqrt(x[p + 1] * x[p + 1] + 1.0)
                - v[p - 1, 0] * jnp.sqrt(x[p - 1] * x[p - 1] + 1.0)
            ) / grid.dx2 / dm2[p, 0]

        wall_omega = lax.cond((fi >= ia - 1) & (fi <= ib + 1), corrected, lambda z: z, wall_omega)
        omega = omega.at[p, 0].set(wall_omega)
        omega = omega.at[p, -1].set(0.0)
        psi = psi.at[p, -1].set((x[p] + config.circulation) * (y[-1] - 1.0))
        u = u.at[p, -1].set((x[p] + config.circulation) / dm[p, -1])
        v = v.at[p, -1].set(-(y[-1] - 1.0) / dm[p, -1])
        return omega, psi, u, v, factor, amewa

    def timestep_body(timestep, fields):
        omega, psi, u, v = fields
        old_omega = omega
        center = (
            old_omega[1:-1, 1:-1] * (1.0 - grid.alpha / dm2[1:-1, 1:-1])
            + old_omega[2:, 1:-1]
            * (-grid.cx2 * u[2:, 1:-1] * dm[2:, 1:-1] + grid.alpha_x)
            / dm2[1:-1, 1:-1]
            + old_omega[:-2, 1:-1]
            * (grid.cx2 * u[:-2, 1:-1] * dm[:-2, 1:-1] + grid.alpha_x)
            / dm2[1:-1, 1:-1]
            + old_omega[1:-1, 2:]
            * (-grid.cy2 * v[1:-1, 2:] * dm[1:-1, 2:] + grid.alpha_y)
            / dm2[1:-1, 1:-1]
            + old_omega[1:-1, :-2]
            * (grid.cy2 * v[1:-1, :-2] * dm[1:-1, :-2] + grid.alpha_y)
            / dm2[1:-1, 1:-1]
        )
        omega = omega.at[1:-1, 1:-1].set(center)
        psi = solve_psi(psi, omega)

        factor = jnp.sin(2.0 * FORTRAN_PI * config.jet_frequency * timestep * config.dt)
        amewa = (ia - ((config.nx + 1) // 2 + 1)) * grid.dx
        omega, psi, u, v, _, _ = lax.fori_loop(
            0, config.nx + 2, lower_point, (omega, psi, u, v, factor, amewa)
        )

        analytic_left_psi = (x[0] + config.circulation) * (y[q] - 1.0)
        analytic_right_psi = (x[-1] + config.circulation) * (y[q] - 1.0)
        omega = omega.at[0, q].set(jnp.where(low, omega[1, q], 0.0))
        psi = psi.at[0, q].set(jnp.where(low, psi[1, q], analytic_left_psi))
        u = u.at[0, q].set(jnp.where(low, u[1, q], (x[0] + config.circulation) / dm[0, q]))
        v = v.at[0, q].set(jnp.where(low, v[1, q], -(y[q] - 1.0) / dm[0, q]))
        omega = omega.at[-1, q].set(jnp.where(low, omega[-2, q], 0.0))
        psi = psi.at[-1, q].set(jnp.where(low, psi[-2, q], analytic_right_psi))
        u = u.at[-1, q].set(jnp.where(low, u[-2, q], (x[-1] + config.circulation) / dm[-1, q]))
        v = v.at[-1, q].set(jnp.where(low, v[-2, q], -(y[q] - 1.0) / dm[-1, q]))

        u = u.at[1:-1, 1:-1].set(
            (psi[1:-1, 2:] - psi[1:-1, :-2]) / grid.dy2 / dm[1:-1, 1:-1]
        )
        v = v.at[1:-1, 1:-1].set(
            -(psi[2:, 1:-1] - psi[:-2, 1:-1]) / grid.dx2 / dm[1:-1, 1:-1]
        )
        return omega, psi, u, v

    @jax.jit
    def run(fields):
        return lax.fori_loop(1, steps + 1, timestep_body, fields)

    return run


def run_jax(
    config: SimulationConfig,
    steps: int,
    state: FlowState | None = None,
    *,
    fixed_psi_iterations: int | None = None,
) -> FlowState:
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    state = initial_state(config) if state is None else state.copy()
    fields = tuple(jnp.asarray(a) for a in (state.omega, state.psi, state.u, state.v))
    result = _runner(config, steps, fixed_psi_iterations or 0)(fields)
    return FlowState(*(np.asarray(jax.device_get(a)) for a in result))

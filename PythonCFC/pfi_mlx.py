"""Apple-Silicon MLX backend (GPU float32, CPU float64 fallback)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .pfi_solver import FORTRAN_PI, FlowState, SimulationConfig, initial_state, make_grid


def _replace_interior(mx, array, interior):
    middle = mx.concatenate((array[1:-1, :1], interior, array[1:-1, -1:]), axis=1)
    return mx.concatenate((array[:1], middle, array[-1:]), axis=0)


def _replace_columns(mx, array, lower, upper):
    return mx.concatenate((lower[:, None], array[:, 1:-1], upper[:, None]), axis=1)


def _replace_rows(mx, array, left, right):
    return mx.concatenate((left[None, :], array[1:-1], right[None, :]), axis=0)


@lru_cache(maxsize=32)
def _fixed_runner(config: SimulationConfig, fixed_iterations: int):
    import mlx.core as mx

    grid = make_grid(config)
    dtype = mx.float32 if mx.default_device() == mx.gpu else mx.float64
    x, y = mx.array(grid.x, dtype=dtype), mx.array(grid.y, dtype=dtype)
    dm, dm2 = mx.array(grid.dm, dtype=dtype), mx.array(grid.dm2, dtype=dtype)
    fi = mx.arange(1, config.nx + 3)
    q = mx.arange(1, config.my + 1)
    ia = config.jet_start if config.jet_start is not None else config.nx + 4
    ib = config.jet_end if config.jet_end is not None else config.nx + 4
    low = q + 1 <= config.boundary_layers

    def step(omega, psi, u, v, timestep):
        center = (
            omega[1:-1, 1:-1] * (1.0 - grid.alpha / dm2[1:-1, 1:-1])
            + omega[2:, 1:-1]
            * (-grid.cx2 * u[2:, 1:-1] * dm[2:, 1:-1] + grid.alpha_x)
            / dm2[1:-1, 1:-1]
            + omega[:-2, 1:-1]
            * (grid.cx2 * u[:-2, 1:-1] * dm[:-2, 1:-1] + grid.alpha_x)
            / dm2[1:-1, 1:-1]
            + omega[1:-1, 2:]
            * (-grid.cy2 * v[1:-1, 2:] * dm[1:-1, 2:] + grid.alpha_y)
            / dm2[1:-1, 1:-1]
            + omega[1:-1, :-2]
            * (grid.cy2 * v[1:-1, :-2] * dm[1:-1, :-2] + grid.alpha_y)
            / dm2[1:-1, 1:-1]
        )
        omega = _replace_interior(mx, omega, center)

        for _ in range(fixed_iterations):
            interior = grid.kappa_a * (
                grid.dxx * omega[1:-1, 1:-1] * dm2[1:-1, 1:-1]
                + psi[2:, 1:-1]
                + psi[:-2, 1:-1]
                + grid.kappa2 * (psi[1:-1, 2:] + psi[1:-1, :-2])
            )
            psi = _replace_interior(mx, psi, interior)

        factor = mx.sin(2.0 * FORTRAN_PI * config.jet_frequency * timestep * config.dt)
        amewa = (ia - ((config.nx + 1) // 2 + 1)) * grid.dx
        primitive = (
            -0.5 * amewa * mx.sqrt(mx.array(amewa * amewa + 1.0, dtype=dtype))
            - 0.5 * mx.sinh(mx.array(amewa, dtype=dtype))
            + 0.5 * x * mx.sqrt(x * x + 1.0)
            + 0.5 * mx.sinh(x)
        )
        jet_psi = -config.jet_amplitude * primitive * factor
        lower_psi = mx.where((fi >= ia) & (fi <= ib), jet_psi, 0.0)
        lower_psi = mx.where(fi > ib, jet_psi[min(ib - 1, config.nx + 1)], lower_psi)
        lower_v = mx.where((fi > ia) & (fi < ib), config.jet_amplitude * factor, 0.0)
        lower_omega = (
            (7.0 * lower_psi - 8.0 * psi[:, 1] + psi[:, 2]) / (2.0 * grid.dyy) / dm2[:, 0]
        )
        # Match the ordered Fortran loop: v(i-1) is current, while v(i+1)
        # still contains the previous timestep's wall velocity.
        v_plus = mx.concatenate((v[1:, 0], mx.zeros((1,), dtype=dtype)))
        v_minus = mx.concatenate((mx.zeros((1,), dtype=dtype), lower_v[:-1]))
        correction = (
            v_plus * mx.sqrt(mx.concatenate((x[1:], x[-1:])) ** 2 + 1.0)
            - v_minus * mx.sqrt(mx.concatenate((x[:1], x[:-1])) ** 2 + 1.0)
        ) / grid.dx2 / dm2[:, 0]
        lower_omega = lower_omega + mx.where((fi >= ia - 1) & (fi <= ib + 1), correction, 0.0)
        upper_psi = (x + config.circulation) * (y[-1] - 1.0)
        upper_u = (x + config.circulation) / dm[:, -1]
        upper_v = -(y[-1] - 1.0) / dm[:, -1]
        zeros_x = mx.zeros((config.nx + 2,), dtype=dtype)
        omega = _replace_columns(mx, omega, lower_omega, zeros_x)
        psi = _replace_columns(mx, psi, lower_psi, upper_psi)
        u = _replace_columns(mx, u, zeros_x, upper_u)
        v = _replace_columns(mx, v, lower_v, upper_v)

        left_psi = mx.where(low, psi[1, q], (x[0] + config.circulation) * (y[q] - 1.0))
        right_psi = mx.where(low, psi[-2, q], (x[-1] + config.circulation) * (y[q] - 1.0))
        left_omega = mx.where(low, omega[1, q], 0.0)
        right_omega = mx.where(low, omega[-2, q], 0.0)
        left_u = mx.where(low, u[1, q], (x[0] + config.circulation) / dm[0, q])
        right_u = mx.where(low, u[-2, q], (x[-1] + config.circulation) / dm[-1, q])
        left_v = mx.where(low, v[1, q], -(y[q] - 1.0) / dm[0, q])
        right_v = mx.where(low, v[-2, q], -(y[q] - 1.0) / dm[-1, q])
        omega = _replace_rows(
            mx,
            omega,
            mx.concatenate((lower_omega[:1], left_omega, zeros_x[:1])),
            mx.concatenate((lower_omega[-1:], right_omega, zeros_x[:1])),
        )
        psi = _replace_rows(
            mx,
            psi,
            mx.concatenate((lower_psi[:1], left_psi, upper_psi[:1])),
            mx.concatenate((lower_psi[-1:], right_psi, upper_psi[-1:])),
        )
        u = _replace_rows(
            mx,
            u,
            mx.concatenate((zeros_x[:1], left_u, upper_u[:1])),
            mx.concatenate((zeros_x[:1], right_u, upper_u[-1:])),
        )
        v = _replace_rows(
            mx,
            v,
            mx.concatenate((lower_v[:1], left_v, upper_v[:1])),
            mx.concatenate((lower_v[-1:], right_v, upper_v[-1:])),
        )

        interior_u = (psi[1:-1, 2:] - psi[1:-1, :-2]) / grid.dy2 / dm[1:-1, 1:-1]
        interior_v = -(psi[2:, 1:-1] - psi[:-2, 1:-1]) / grid.dx2 / dm[1:-1, 1:-1]
        return omega, psi, _replace_interior(mx, u, interior_u), _replace_interior(mx, v, interior_v)

    return mx.compile(step)


def run_mlx(
    config: SimulationConfig,
    steps: int,
    state: FlowState | None = None,
    *,
    fixed_psi_iterations: int | None = None,
) -> FlowState:
    """Run MLX on the Metal GPU.

    MLX's GPU does not support float64.  The optimized backend therefore uses
    float32 and requires a fixed Jacobi count, which also avoids a device sync
    on every convergence check.
    """
    if fixed_psi_iterations is None:
        raise ValueError("MLX requires fixed_psi_iterations for an efficient GPU run")
    import mlx.core as mx

    state = initial_state(config) if state is None else state.copy()
    dtype = mx.float32 if mx.default_device() == mx.gpu else mx.float64
    fields = tuple(mx.array(a, dtype=dtype) for a in (state.omega, state.psi, state.u, state.v))
    step = _fixed_runner(config, fixed_psi_iterations)
    for timestep in range(1, steps + 1):
        fields = step(*fields, mx.array(timestep, dtype=mx.int32))
        mx.eval(*fields)
    return FlowState(*(np.asarray(a) for a in fields))

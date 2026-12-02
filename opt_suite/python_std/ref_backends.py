"""Reference wrapper for the untouched PythonCFC backends (numpy, numba, jax).

Example:
    uv run --no-sync python -m opt_suite.python_std.ref_backends \
        --backend numba --repeats 5 --warmup 1
"""

from __future__ import annotations

import argparse
import os
import statistics
import time

import numpy as np

from opt_suite.spec import (
    BENCH_STEPS,
    BENCH_TOLERANCE,
    benchmark_config,
    emit_progress,
    emit_result,
    load_reference_state,
    poisson_residual_inf,
)
from PythonCFC.pfi_solver import (
    FlowState,
    SimulationConfig,
    make_grid,
    maximum_field_error,
    run_backend,
    run_numpy,
)


def _strict_inner_poisson_residual(state: FlowState, config: SimulationConfig) -> float:
    """Poisson residual on strictly inner points [2:-2, 2:-2] unaffected by boundary overwrite."""
    grid = make_grid(config)
    psi = state.psi
    lap = (
        psi[2:, 1:-1]
        + psi[:-2, 1:-1]
        + grid.kappa2 * (psi[1:-1, 2:] + psi[1:-1, :-2])
        - 2.0 * (1.0 + grid.kappa2) * psi[1:-1, 1:-1]
    )
    rhs = -grid.dxx * state.omega[1:-1, 1:-1] * grid.dm2[1:-1, 1:-1]
    return float(np.max(np.abs(lap[1:-1, 1:-1] - rhs[1:-1, 1:-1])))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark untouched PythonCFC reference backends on the canonical workload."
    )
    parser.add_argument(
        "--backend",
        type=str,
        required=True,
        choices=("numpy", "numba", "jax"),
        help="Untouched PythonCFC backend to benchmark",
    )
    parser.add_argument("--repeats", type=int, default=5, help="Number of timed steady-state repeats")
    parser.add_argument("--warmup", type=int, default=1, help="Number of untimed warmup runs")
    parser.add_argument("--steps", type=int, default=BENCH_STEPS, help="Number of timesteps")
    parser.add_argument("--tolerance", type=float, default=BENCH_TOLERANCE, help="Jacobi convergence tolerance")
    parser.add_argument("--label", type=str, default=None, help="Override label (default: P_ref_<backend>)")
    parser.add_argument(
        "--numba-threads",
        type=int,
        default=None,
        help="Optional Numba thread count override (default: untouched environment default)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")
    if args.warmup < 0:
        raise ValueError("--warmup must be nonnegative")

    if args.backend == "numba" and args.numba_threads is not None:
        os.environ["NUMBA_NUM_THREADS"] = str(args.numba_threads)
        import numba

        numba.set_num_threads(args.numba_threads)

    label = args.label or f"P_ref_{args.backend}"
    config = benchmark_config(steps=args.steps, tolerance=args.tolerance)

    # Warmup runs (excluded from steady-state timings).
    warmup_seconds = 0.0
    psi_iterations_total: int | None = None
    if args.warmup > 0:
        t_warm_start = time.perf_counter()
        for w in range(args.warmup):
            if args.backend == "numpy" and w == args.warmup - 1:
                _, diags = run_numpy(config, args.steps)
                psi_iterations_total = sum(d.psi_iterations for d in diags)
            else:
                run_backend(args.backend, config, args.steps)
        warmup_seconds = time.perf_counter() - t_warm_start

    # Steady-state timed repeats calling untouched run_backend directly.
    times: list[float] = []
    final_state: FlowState | None = None
    for idx in range(args.repeats):
        t0 = time.perf_counter()
        final_state = run_backend(args.backend, config, args.steps)
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        emit_progress(
            pct=100.0 * (idx + 1) / args.repeats,
            current=idx + 1,
            total=args.repeats,
            msg=f"{label} repeat {idx + 1}/{args.repeats}: {elapsed:.4f}s",
        )

    assert final_state is not None
    jacobi_ref = load_reference_state("jacobi")
    exact_ref = load_reference_state("exact")
    errors_vs_jacobi = maximum_field_error(final_state, jacobi_ref)
    errors_vs_exact = maximum_field_error(final_state, exact_ref)

    median_s = statistics.median(times)
    mean_s = statistics.mean(times)
    stdev_s = statistics.stdev(times) if len(times) > 1 else 0.0

    extra: dict[str, object] = {
        "backend": args.backend,
        "warmup_seconds": warmup_seconds,
        "post_boundary_full_interior_residual": poisson_residual_inf(final_state, config),
        "psi_iterations_exposed": psi_iterations_total is not None,
    }
    if args.backend == "numba":
        import numba

        extra["numba_threads"] = int(numba.get_num_threads())
        try:
            extra["numba_threading_layer"] = numba.threading_layer()
        except ValueError:
            extra["numba_threading_layer"] = "uninitialized"

    payload = {
        "label": label,
        "language": "python",
        "phase": "reference",
        "flags": {},
        "nx": config.nx,
        "my": config.my,
        "steps": args.steps,
        "tolerance": config.tolerance,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "median_seconds": median_s,
        "min_seconds": min(times),
        "max_seconds": max(times),
        "mean_seconds": mean_s,
        "stdev_seconds": stdev_s,
        "seconds_per_step": median_s / args.steps if args.steps > 0 else 0.0,
        "times_seconds": times,
        "psi_iterations_total": psi_iterations_total,
        "final_poisson_residual": _strict_inner_poisson_residual(final_state, config),
        "errors_vs_jacobi_ref": errors_vs_jacobi,
        "max_err_vs_jacobi_ref": max(errors_vs_jacobi.values()),
        "errors_vs_exact_ref": errors_vs_exact,
        "max_err_vs_exact_ref": max(errors_vs_exact.values()),
        "extra": extra,
    }
    emit_result(payload)


if __name__ == "__main__":
    main()

"""CLI runner for the Phase 2 Python Numerical Optimization Suite (6 solvers x 2 x 2 x 2 = 48).

Example:
    uv run --no-sync python -m opt_suite.python_num.runner \
        --solver dst2d --extrap 0 --mixed 1 --flux 1 \
        --repeats 7 --warmup 2 --label P_num_dst2d_e0_m1_f1
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

_DEFAULT_NUMBA_THREADS = 6
_DEFAULT_FFTW_THREADS = 4
_LIBOMP_CANDIDATE_DIRS = (
    "/opt/homebrew/opt/libomp/lib",
    "/usr/local/opt/libomp/lib",
)
_SOLVER_CHOICES = ("jacobi", "rbsor", "linesor", "mg", "dst_thomas", "dst2d")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a single configuration of the Phase 2 Python Numerical Optimization Suite."
    )
    parser.add_argument(
        "--solver",
        type=str,
        choices=_SOLVER_CHOICES,
        default="dst2d",
        help="Poisson solver algorithm",
    )
    parser.add_argument(
        "--extrap",
        type=int,
        choices=(0, 1),
        default=0,
        help="N1_extrap: temporal warm-start extrapolation psi_guess = 2*psi - psi_prev (0/1)",
    )
    parser.add_argument(
        "--mixed",
        type=int,
        choices=(0, 1),
        default=0,
        help="N2_mixed_fp32: delta-formulation FP32/FP64 mixed-precision refinement (0/1)",
    )
    parser.add_argument(
        "--flux",
        type=int,
        choices=(0, 1),
        default=0,
        help="N3_flux_fuse: scaled flux formulation uhat=u*dm, vhat=v*dm (0/1)",
    )
    parser.add_argument("--repeats", type=int, default=7, help="Number of timed steady-state repeats")
    parser.add_argument("--warmup", type=int, default=2, help="Number of untimed warmup runs")
    parser.add_argument("--steps", type=int, default=20, help="Number of timesteps")
    parser.add_argument("--tolerance", type=float, default=1.0e-6, help="Iterative Poisson solver tolerance")
    parser.add_argument(
        "--label",
        type=str,
        default=None,
        help="Override benchmark label (default: P_num_<solver>_e<extrap>_m<mixed>_f<flux>)",
    )
    parser.add_argument(
        "--numba-threads",
        type=int,
        default=_DEFAULT_NUMBA_THREADS,
        help="Numba OpenMP thread count",
    )
    parser.add_argument(
        "--fftw-threads",
        type=int,
        default=_DEFAULT_FFTW_THREADS,
        help="FFTW3 worker thread count for dst_thomas / dst2d",
    )
    parser.add_argument(
        "--force-scipy",
        action="store_true",
        help="Force SciPy PocketFFT fallback even when FFTW3 is installed (for verification)",
    )
    parser.add_argument(
        "--no-omp-bootstrap",
        action="store_true",
        help="Disable macOS libomp active-wait execve bootstrap",
    )
    return parser.parse_args(argv)


def _bootstrap_numba_omp(numba_threads: int, disabled: bool) -> None:
    """Enable Numba's low-latency OpenMP active-wait pool on macOS before importing numba."""
    if disabled or numba_threads <= 1:
        return

    os.environ["NUMBA_NUM_THREADS"] = str(numba_threads)
    if sys.platform == "darwin" and os.environ.get("_OPT_SUITE_NUM_OMP_READY") != "1":
        for lib_dir in _LIBOMP_CANDIDATE_DIRS:
            if (Path(lib_dir) / "libomp.dylib").exists():
                env = os.environ.copy()
                existing_dyld = env.get("DYLD_LIBRARY_PATH", "")
                if lib_dir not in existing_dyld.split(":"):
                    env["DYLD_LIBRARY_PATH"] = f"{lib_dir}:{existing_dyld}" if existing_dyld else lib_dir
                env["NUMBA_THREADING_LAYER"] = "omp"
                env["OMP_WAIT_POLICY"] = "ACTIVE"
                env["NUMBA_NUM_THREADS"] = str(numba_threads)
                env["_OPT_SUITE_NUM_OMP_READY"] = "1"
                os.execve(
                    sys.executable,
                    [sys.executable, "-m", "opt_suite.python_num.runner", *sys.argv[1:]],
                    env,
                )
                return


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")
    if args.warmup < 0:
        raise ValueError("--warmup must be nonnegative")

    _bootstrap_numba_omp(args.numba_threads, args.no_omp_bootstrap)

    # Deferred imports so Numba initializes with the bootstrapped OpenMP environment.
    import numba
    import numpy as np

    from opt_suite.python_num.solvers import USE_PARALLEL, build_solver_plan, run_with_plan
    from opt_suite.spec import benchmark_config, emit_progress, emit_result, load_reference_state
    from PythonCFC.pfi_solver import FlowState, initial_state, maximum_field_error

    if USE_PARALLEL and args.numba_threads > 0:
        max_nt = numba.config.NUMBA_NUM_THREADS
        numba.set_num_threads(min(args.numba_threads, max_nt))

    label = args.label or f"P_num_{args.solver}_e{args.extrap}_m{args.mixed}_f{args.flux}"
    config = benchmark_config(steps=args.steps, tolerance=args.tolerance)
    base_state = initial_state(config)
    work_state = base_state.copy()

    def _reset_state(dst: FlowState, src: FlowState) -> None:
        np.copyto(dst.omega, src.omega)
        np.copyto(dst.psi, src.psi)
        np.copyto(dst.u, src.u)
        np.copyto(dst.v, src.v)

    # Warmup: includes FFTW_MEASURE plan creation + Numba LLVM JIT compilation + warmup runs.
    t_warm_start = time.perf_counter()
    plan = build_solver_plan(
        config,
        solver=args.solver,
        extrap=args.extrap,
        mixed=args.mixed,
        flux=args.flux,
        fftw_threads=args.fftw_threads,
        force_scipy=args.force_scipy,
    )
    for _ in range(args.warmup):
        _reset_state(work_state, base_state)
        run_with_plan(plan, args.steps, state=work_state, in_place=True)
    warmup_seconds = time.perf_counter() - t_warm_start

    # Steady-state timed repeats.
    times: list[float] = []
    last_metrics = None
    for idx in range(args.repeats):
        _reset_state(work_state, base_state)
        t0 = time.perf_counter()
        _, metrics = run_with_plan(plan, args.steps, state=work_state, in_place=True)
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        last_metrics = metrics
        emit_progress(
            pct=100.0 * (idx + 1) / args.repeats,
            current=idx + 1,
            total=args.repeats,
            msg=f"{label} repeat {idx + 1}/{args.repeats}: {elapsed:.5f}s",
        )

    assert last_metrics is not None

    jacobi_ref = load_reference_state("jacobi")
    exact_ref = load_reference_state("exact")
    errors_vs_jacobi = maximum_field_error(work_state, jacobi_ref)
    errors_vs_exact = maximum_field_error(work_state, exact_ref)

    median_s = statistics.median(times)
    mean_s = statistics.mean(times)
    stdev_s = statistics.stdev(times) if len(times) > 1 else 0.0

    if USE_PARALLEL:
        try:
            numba_layer = numba.threading_layer()
        except ValueError:
            numba_layer = "omp"
        numba_nt = int(numba.get_num_threads())
    else:
        numba_layer = "sequential"
        numba_nt = 1

    extra: dict[str, object] = {
        "warmup_seconds": warmup_seconds,
        "fft_backend": plan.fft_backend,
        "fftw_threads": int(plan.fftw_threads),
        "numba_threads": numba_nt,
        "numba_threading_layer": numba_layer,
        "omega_sor": float(plan.omega_sor),
        "omega_line": float(plan.omega_line),
        "mg_levels": int(plan.mg_n_levels),
    }

    payload = {
        "label": label,
        "language": "python",
        "phase": "numerical",
        "flags": {
            "solver": args.solver,
            "N1_extrap": int(args.extrap),
            "N2_mixed_fp32": int(args.mixed),
            "N3_flux_fuse": int(args.flux),
        },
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
        "psi_iterations_total": last_metrics.psi_iterations_total,
        "final_poisson_residual": last_metrics.final_poisson_residual,
        "errors_vs_jacobi_ref": errors_vs_jacobi,
        "max_err_vs_jacobi_ref": max(errors_vs_jacobi.values()),
        "errors_vs_exact_ref": errors_vs_exact,
        "max_err_vs_exact_ref": max(errors_vs_exact.values()),
        "extra": extra,
    }
    emit_result(payload)


if __name__ == "__main__":
    main()

"""CLI runner for the Phase 1 Python Standard Code Optimization Suite (P1-P5).

Example:
    uv run --no-sync python -m opt_suite.python_std.runner \
        --p1 1 --p2 1 --p3 1 --p4 1 --p5 1 --repeats 5 --warmup 1 --label P_std_11111
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

# Keep defaults in sync with opt_suite.python_std.solvers (parsed before numba import).
_DEFAULT_NUMBA_THREADS = 7
_DEFAULT_NUMPY_THREADS = 4
_LIBOMP_CANDIDATE_DIRS = (
    "/opt/homebrew/opt/libomp/lib",
    "/usr/local/opt/libomp/lib",
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a single P1-P5 configuration of the Phase 1 Python optimization suite."
    )
    parser.add_argument("--p1", type=int, choices=(0, 1), default=0, help="Loop-invariant RHS precomp + reciprocal tables")
    parser.add_argument("--p2", type=int, choices=(0, 1), default=0, help="Zero-copy ping-pong & preallocated scratch / in-place ufuncs")
    parser.add_argument("--p3", type=int, choices=(0, 1), default=0, help="Numba LLVM JIT compilation of full timestep loop")
    parser.add_argument("--p4", type=int, choices=(0, 1), default=0, help="Branchless SIMD vectorization + fastmath/boundscheck=False + vectorized boundaries")
    parser.add_argument("--p5", type=int, choices=(0, 1), default=0, help="Multi-threaded parallel execution")
    parser.add_argument("--repeats", type=int, default=5, help="Number of timed steady-state repeats")
    parser.add_argument("--warmup", type=int, default=1, help="Number of untimed warmup runs (includes JIT compile)")
    parser.add_argument("--steps", type=int, default=20, help="Number of timesteps")
    parser.add_argument("--tolerance", type=float, default=1.0e-6, help="Jacobi convergence tolerance")
    parser.add_argument("--label", type=str, default=None, help="Override benchmark label (default: P_std_<p1..p5>)")
    parser.add_argument("--numba-threads", type=int, default=_DEFAULT_NUMBA_THREADS, help="Numba thread count when P3=1 and P5=1")
    parser.add_argument("--numpy-threads", type=int, default=_DEFAULT_NUMPY_THREADS, help="ThreadPoolExecutor worker count when P3=0 and P5=1")
    return parser.parse_args(argv)


def _bootstrap_numba_threading(p3: int, p5: int, numba_threads: int) -> None:
    """Configure Numba threading BEFORE importing numba.

    On macOS with Homebrew libomp installed, Numba's bundled ``omppool`` needs
    ``DYLD_LIBRARY_PATH`` at process launch to resolve ``@rpath/libomp.dylib``.
    When P3=1 and P5=1 we perform a one-shot ``os.execve`` with OpenMP active-wait
    enabled, which cuts barrier latency ~10x vs Numba's default ``workqueue``.
    If ``libomp.dylib`` is unavailable, we fall back cleanly to ``workqueue`` with
    ``NUMBA_NUM_THREADS`` set prior to import.
    """
    if not (p3 == 1 and p5 == 1):
        return

    os.environ["NUMBA_NUM_THREADS"] = str(numba_threads)

    if sys.platform == "darwin" and os.environ.get("_OPT_SUITE_OMP_READY") != "1":
        for lib_dir in _LIBOMP_CANDIDATE_DIRS:
            if (Path(lib_dir) / "libomp.dylib").exists():
                env = os.environ.copy()
                existing_dyld = env.get("DYLD_LIBRARY_PATH", "")
                if lib_dir not in existing_dyld.split(":"):
                    env["DYLD_LIBRARY_PATH"] = f"{lib_dir}:{existing_dyld}" if existing_dyld else lib_dir
                env["NUMBA_THREADING_LAYER"] = "omp"
                env["OMP_WAIT_POLICY"] = "ACTIVE"
                env["NUMBA_NUM_THREADS"] = str(numba_threads)
                env["_OPT_SUITE_OMP_READY"] = "1"
                os.execve(
                    sys.executable,
                    [sys.executable, "-m", "opt_suite.python_std.runner", *sys.argv[1:]],
                    env,
                )
                return


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")
    if args.warmup < 0:
        raise ValueError("--warmup must be nonnegative")

    _bootstrap_numba_threading(args.p3, args.p5, args.numba_threads)

    # Deferred imports so Numba reads the configured threading env vars on load.
    from opt_suite.python_std.solvers import StdFlags, run_python_std
    from opt_suite.spec import (
        benchmark_config,
        emit_progress,
        emit_result,
        load_reference_state,
    )
    from PythonCFC.pfi_solver import initial_state, maximum_field_error

    flags = StdFlags(
        p1=bool(args.p1),
        p2=bool(args.p2),
        p3=bool(args.p3),
        p4=bool(args.p4),
        p5=bool(args.p5),
    )
    label = args.label or flags.label
    config = benchmark_config(steps=args.steps, tolerance=args.tolerance)

    if flags.p3 and flags.p5:
        import numba

        numba.set_num_threads(args.numba_threads)

    # Warmup runs (excluded from steady-state timings; records compile + warmup cost).
    warmup_seconds = 0.0
    measured_residual: float | None = None
    if args.warmup > 0:
        t_warm_start = time.perf_counter()
        for w in range(args.warmup):
            st = initial_state(config)
            res = run_python_std(
                config,
                args.steps,
                flags,
                state=st,
                in_place=True,
                numpy_threads=args.numpy_threads,
                measure_final_residual=(w == args.warmup - 1),
            )
            if w == args.warmup - 1:
                measured_residual = res.final_poisson_residual
        warmup_seconds = time.perf_counter() - t_warm_start

    # Steady-state timed repeats from freshly initialized state each time.
    times: list[float] = []
    last_result = None
    for idx in range(args.repeats):
        st = initial_state(config)
        t0 = time.perf_counter()
        res = run_python_std(
            config,
            args.steps,
            flags,
            state=st,
            in_place=True,
            numpy_threads=args.numpy_threads,
            measure_final_residual=False,
        )
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        last_result = res
        emit_progress(
            pct=100.0 * (idx + 1) / args.repeats,
            current=idx + 1,
            total=args.repeats,
            msg=f"{label} repeat {idx + 1}/{args.repeats}: {elapsed:.4f}s",
        )

    assert last_result is not None
    if measured_residual is None:
        verify_res = run_python_std(
            config,
            args.steps,
            flags,
            state=initial_state(config),
            in_place=True,
            numpy_threads=args.numpy_threads,
            measure_final_residual=True,
        )
        measured_residual = verify_res.final_poisson_residual

    jacobi_ref = load_reference_state("jacobi")
    exact_ref = load_reference_state("exact")
    errors_vs_jacobi = maximum_field_error(last_result.state, jacobi_ref)
    errors_vs_exact = maximum_field_error(last_result.state, exact_ref)

    median_s = statistics.median(times)
    mean_s = statistics.mean(times)
    stdev_s = statistics.stdev(times) if len(times) > 1 else 0.0

    extra: dict[str, object] = {
        "code": flags.code,
        "warmup_seconds": warmup_seconds,
    }
    if flags.p3:
        import numba

        extra["numba_threads"] = int(numba.get_num_threads()) if flags.p5 else 1
        if flags.p5:
            try:
                extra["numba_threading_layer"] = numba.threading_layer()
            except ValueError:
                extra["numba_threading_layer"] = "uninitialized"
        else:
            extra["numba_threading_layer"] = "sequential"
    else:
        extra["numpy_threads"] = int(args.numpy_threads) if flags.p5 else 1

    payload = {
        "label": label,
        "language": "python",
        "phase": "standard",
        "flags": flags.as_dict(),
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
        "psi_iterations_total": last_result.psi_iterations_total,
        "final_poisson_residual": measured_residual,
        "errors_vs_jacobi_ref": errors_vs_jacobi,
        "max_err_vs_jacobi_ref": max(errors_vs_jacobi.values()),
        "errors_vs_exact_ref": errors_vs_exact,
        "max_err_vs_exact_ref": max(errors_vs_exact.values()),
        "extra": extra,
    }
    emit_result(payload)


if __name__ == "__main__":
    main()

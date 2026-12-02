"""Warm-compile, validate, and benchmark every Python backend."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

import numpy as np

from PythonCFC.pfi_solver import SimulationConfig, maximum_field_error, run_backend


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=199)
    parser.add_argument("--my", type=int, default=399)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--psi-iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--numba-threads", type=int, default=2)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    config = SimulationConfig(nx=args.nx, my=args.my)
    import numba

    numba.set_num_threads(args.numba_threads)
    kwargs = {"fixed_psi_iterations": args.psi_iterations}
    reference = run_backend("numpy", config, args.steps, **kwargs)
    results = []

    for backend in ("numpy", "numba", "jax", "mlx"):
        warm_start = time.perf_counter()
        candidate = run_backend(backend, config, args.steps, **kwargs)
        compile_and_run = time.perf_counter() - warm_start
        errors = maximum_field_error(candidate, reference)
        scale = max(float(np.max(np.abs(reference.psi))), 1.0)
        timings = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            run_backend(backend, config, args.steps, **kwargs)
            timings.append(time.perf_counter() - start)
        median = statistics.median(timings)
        results.append(
            {
                "backend": backend,
                "median_seconds": median,
                "seconds_per_step": median / args.steps,
                "compile_and_first_run_seconds": compile_and_run,
                "max_absolute_error": max(errors.values()),
                "max_error_relative_to_psi_scale": max(errors.values()) / scale,
            }
        )

    results.sort(key=lambda item: item["median_seconds"])
    payload = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "shape": [args.nx + 2, args.my + 2],
        "steps": args.steps,
        "psi_iterations_per_step": args.psi_iterations,
        "repeats": args.repeats,
        "numba_threads": args.numba_threads,
        "winner": results[0]["backend"],
        "results": results,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"shape={payload['shape']} steps={args.steps} jacobi={args.psi_iterations}")
        for item in results:
            print(
                f"{item['backend']:>5}: {item['median_seconds']:.6f}s  "
                f"{item['seconds_per_step']:.6f}s/step  "
                f"max_error={item['max_absolute_error']:.3e}  "
                f"first={item['compile_and_first_run_seconds']:.3f}s"
            )
        print(f"winner: {payload['winner']}")


if __name__ == "__main__":
    main()

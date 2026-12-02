"""Command-line entry point for the parabolic-flow Python solvers."""

from __future__ import annotations

import argparse
import time

from PythonCFC.pfi_solver import SimulationConfig, maximum_field_error, run_backend


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "numba", "jax", "mlx"), default="numba")
    parser.add_argument("--nx", type=int, default=199)
    parser.add_argument("--my", type=int, default=399)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--psi-iterations", type=int, help="fixed Jacobi count (required by MLX)")
    parser.add_argument("--numba-threads", type=int, default=2)
    parser.add_argument("--tolerance", type=float, default=1.0e-5)
    parser.add_argument("--verify", action="store_true", help="compare final fields with NumPy")
    args = parser.parse_args()

    config = SimulationConfig(nx=args.nx, my=args.my, tolerance=args.tolerance)
    if args.backend == "numba":
        import numba

        numba.set_num_threads(args.numba_threads)
    start = time.perf_counter()
    state = run_backend(args.backend, config, args.steps, fixed_psi_iterations=args.psi_iterations)
    elapsed = time.perf_counter() - start
    print(f"{args.backend}: {elapsed:.6f}s ({elapsed / max(args.steps, 1):.6f}s/step)")
    if args.verify:
        reference = run_backend("numpy", config, args.steps, fixed_psi_iterations=args.psi_iterations)
        print("max absolute field errors:", maximum_field_error(state, reference))


if __name__ == "__main__":
    main()

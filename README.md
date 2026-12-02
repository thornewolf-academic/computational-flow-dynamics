# Computational flow dynamics

This repository contains Dr. Morris' parabolic-flow Fortran solver and matched
Python implementations using NumPy, Numba, JAX, and MLX.

The NumPy backend in `PythonCFC/pfi_solver.py` is the float64 reference. Its
operation order, 1-based jet inputs, convergence test, and boundary updates
match `FortranExperiments/PFI95OMPL_fast.f90`. Numba and JAX retain float64;
MLX uses float32 on Metal because Apple GPUs do not support float64.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/pytest -q

# Warm-compilation is excluded from steady-state benchmark timings.
.venv/bin/python benchmarks/benchmark_backends.py --json

# Run one backend directly. A fixed count is required for MLX.
.venv/bin/python -m PythonCFC.PFI --backend numba --steps 10
.venv/bin/python -m PythonCFC.PFI --backend mlx --steps 10 --psi-iterations 50

# Render the synthetic-jet flow as a Wally Morris-style MP4.
.venv/bin/pip install -e '.[visualization]'
.venv/bin/python visualizations/wally_morris_style.py

# 25-case Re/amplitude sweep, with 2,400 frames encoded per case.
.venv/bin/python visualizations/re_amp_sweep.py
```

The smoke tests compile and run the original Fortran program for both jet and
no-jet cases, parse all four output fields, and compare them to NumPy. Backend
benchmarks use a fixed number of Jacobi iterations so each implementation does
identical work and accelerator timings do not include a device synchronization
on every convergence check.

The benchmark defaults to two Numba worker threads. On the tested M4 Max that
was faster than higher thread counts for this `201 x 401` grid because each
Jacobi sweep is small enough that excess parallel scheduling dominates.
The checked-in `benchmark_results.json` records the latest complete result.

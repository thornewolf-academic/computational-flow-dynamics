from __future__ import annotations

import numpy as np
import pytest

from PythonCFC.pfi_solver import SimulationConfig, maximum_field_error, run_backend
from PythonCFC.pfi_numba import run_numba


@pytest.mark.parametrize(
    ("backend", "absolute_tolerance"),
    [("numba", 1.0e-12), ("jax", 1.0e-12), ("mlx", 3.0e-4)],
)
@pytest.mark.parametrize("jet", [False, True])
def test_backend_matches_numpy_fixed_iteration(
    backend: str, absolute_tolerance: float, jet: bool
) -> None:
    config = SimulationConfig(
        nx=15,
        my=31,
        boundary_layers=4,
        jet_start=7 if jet else None,
        jet_end=10 if jet else None,
        jet_amplitude=0.01 if jet else 0.0,
        jet_frequency=0.06 if jet else 0.0,
    )
    reference = run_backend("numpy", config, 3, fixed_psi_iterations=5)
    actual = run_backend(backend, config, 3, fixed_psi_iterations=5)
    errors = maximum_field_error(actual, reference)
    assert max(errors.values()) < absolute_tolerance
    if backend == "mlx":
        scale = max(np.max(np.abs(reference.psi)), 1.0)
        assert max(errors.values()) / scale < 2.0e-6


def test_numba_chunked_timestep_offset_matches_continuous_jet_run() -> None:
    config = SimulationConfig(
        nx=15,
        my=31,
        boundary_layers=4,
        jet_start=7,
        jet_end=10,
        jet_amplitude=0.01,
        jet_frequency=0.06,
    )
    continuous = run_numba(config, 6, fixed_psi_iterations=5)
    first_chunk = run_numba(config, 3, fixed_psi_iterations=5)
    chunked = run_numba(
        config,
        3,
        first_chunk,
        fixed_psi_iterations=5,
        start_timestep=3,
    )
    assert max(maximum_field_error(chunked, continuous).values()) == 0.0

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from PythonCFC.pfi_solver import FlowState, SimulationConfig, maximum_field_error, run_numpy


ROOT = Path(__file__).parents[1]
FORTRAN = ROOT / "FortranExperiments" / "PFI95OMPL_fast.f90"


@pytest.fixture(scope="session")
def fortran_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    compiler = shutil.which("gfortran")
    if compiler is None:
        pytest.skip("gfortran is not installed")
    binary = tmp_path_factory.mktemp("fortran") / "pfi_fortran"
    subprocess.run(
        [compiler, "-O2", "-fopenmp", "-ffree-line-length-none", str(FORTRAN), "-o", str(binary)],
        check=True,
        cwd=ROOT,
    )
    return binary


def _fortran_run(binary: Path, directory: Path, jet: bool) -> tuple[FlowState, str]:
    nx, my = 15, 31
    jet_answers = "y\n7\n10\n0.01\n0.06\n" if jet else "n\n"
    answers = (
        f"1\n{nx}\n{my}\n{jet_answers}1600\n1.5\n3\n1\n0.00035\n1e-8\n4\n"
        "result.dat\n-1\ny\n"
    )
    completed = subprocess.run(
        [str(binary)],
        input=answers,
        text=True,
        capture_output=True,
        check=True,
        cwd=directory,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
    )
    values = np.fromstring((directory / "result.dat").read_text(), sep=" ")
    field_size = (nx + 2) * (my + 2)
    fields = tuple(
        values[index * field_size : (index + 1) * field_size].reshape(
            (nx + 2, my + 2), order="F"
        )
        for index in range(4)
    )
    return FlowState(*fields), completed.stdout


@pytest.mark.parametrize("jet", [False, True])
def test_numpy_matches_fortran_text_output(fortran_binary: Path, tmp_path: Path, jet: bool) -> None:
    expected, stdout = _fortran_run(fortran_binary, tmp_path, jet)
    config = SimulationConfig(
        nx=15,
        my=31,
        tolerance=1.0e-8,
        boundary_layers=4,
        jet_start=7 if jet else None,
        jet_end=10 if jet else None,
        jet_amplitude=0.01 if jet else 0.0,
        jet_frequency=0.06 if jet else 0.0,
    )
    actual, diagnostics = run_numpy(config, 3)
    assert [item.psi_iterations for item in diagnostics[:2]] == [69, 1494]
    assert "Writing output file" in stdout
    assert max(maximum_field_error(actual, expected).values()) < 5.1e-12

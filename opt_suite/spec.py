"""Canonical benchmark specification, reference state generation, and output protocol."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.fft import dst, idst

from PythonCFC.pfi_solver import (
    FlowState,
    SimulationConfig,
    _boundaries_numpy,
    _omega_numpy,
    initial_state,
    make_grid,
    maximum_field_error,
    run_numpy,
)

ROOT = Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "build" / "ref_states"
JACOBI_REF_NPZ = REF_DIR / "jacobi_tol1e6_ref.npz"
JACOBI_REF_BIN = REF_DIR / "jacobi_tol1e6_ref.bin"
EXACT_REF_NPZ = REF_DIR / "exact_dst_ref.npz"
EXACT_REF_BIN = REF_DIR / "exact_dst_ref.bin"

BENCH_NX = 199
BENCH_MY = 399
BENCH_REYNOLDS = 1600.0
BENCH_CIRCULATION = 1.5
BENCH_DT = 0.001
BENCH_TOLERANCE = 1.0e-6
BENCH_BOUNDARY_LAYERS = 20
BENCH_JET_START = 120
BENCH_JET_END = 130
BENCH_JET_AMPLITUDE = 0.01
BENCH_JET_FREQUENCY = 0.06
BENCH_STEPS = 20


def benchmark_config(steps: int = BENCH_STEPS, tolerance: float = BENCH_TOLERANCE) -> SimulationConfig:
    return SimulationConfig(
        nx=BENCH_NX,
        my=BENCH_MY,
        reynolds=BENCH_REYNOLDS,
        circulation=BENCH_CIRCULATION,
        dt=BENCH_DT,
        tolerance=tolerance,
        boundary_layers=BENCH_BOUNDARY_LAYERS,
        jet_start=BENCH_JET_START,
        jet_end=BENCH_JET_END,
        jet_amplitude=BENCH_JET_AMPLITUDE,
        jet_frequency=BENCH_JET_FREQUENCY,
    )


def emit_progress(pct: float, current: int, total: int, msg: str) -> None:
    payload = {
        "pct": round(float(pct), 2),
        "current": int(current),
        "total": int(total),
        "msg": msg,
    }
    print(f"@@PROGRESS {json.dumps(payload)}", flush=True)


def emit_result(payload: dict[str, Any]) -> None:
    print(f"@@RESULT {json.dumps(payload)}", flush=True)


def poisson_residual_inf(state: FlowState, config: SimulationConfig) -> float:
    """Infinity norm of the discrete Poisson residual L(psi) - rhs on interior points.

    Note: Because boundary updates modify psi on the lower wall after the Poisson
    solve, this computes residual on the strictly inner points [2:-2, 2:-2] as well
    as full interior [1:-1, 1:-1] if called immediately after the Poisson solve.
    """
    grid = make_grid(config)
    psi = state.psi
    lap = (
        psi[2:, 1:-1]
        + psi[:-2, 1:-1]
        + grid.kappa2 * (psi[1:-1, 2:] + psi[1:-1, :-2])
        - 2.0 * (1.0 + grid.kappa2) * psi[1:-1, 1:-1]
    )
    rhs = -grid.dxx * state.omega[1:-1, 1:-1] * grid.dm2[1:-1, 1:-1]
    return float(np.max(np.abs(lap - rhs)))


def _solve_exact_dst_state(config: SimulationConfig, steps: int) -> FlowState:
    grid = make_grid(config)
    state = initial_state(config)
    nx, my = config.nx, config.my
    lam_x = 2.0 * np.cos(np.pi * np.arange(1, nx + 1) / (nx + 1)) - 2.0
    lam_y = 2.0 * np.cos(np.pi * np.arange(1, my + 1) / (my + 1)) - 2.0
    inv_denom = 1.0 / (lam_x[:, None] + grid.kappa2 * lam_y[None, :])
    for step in range(1, steps + 1):
        old_omega = state.omega.copy()
        _omega_numpy(state, old_omega, grid)
        rhs = -grid.dxx * state.omega[1:-1, 1:-1] * grid.dm2[1:-1, 1:-1]
        rhs[0, :] -= state.psi[0, 1:-1]
        rhs[-1, :] -= state.psi[-1, 1:-1]
        rhs[:, 0] -= grid.kappa2 * state.psi[1:-1, 0]
        rhs[:, -1] -= grid.kappa2 * state.psi[1:-1, -1]
        f_hat = dst(dst(rhs, type=1, axis=0), type=1, axis=1)
        state.psi[1:-1, 1:-1] = idst(idst(f_hat * inv_denom, type=1, axis=1), type=1, axis=0)
        _boundaries_numpy(state, config, grid, step)
    return state


def _save_state_pair(state: FlowState, npz_path: Path, bin_path: Path, extra: dict[str, Any] | None = None) -> None:
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    meta = extra or {}
    np.savez(
        npz_path,
        omega=state.omega,
        psi=state.psi,
        u=state.u,
        v=state.v,
        meta_json=json.dumps(meta),
    )
    # Raw Fortran-order float64 stream: omega, psi, u, v consecutively.
    with bin_path.open("wb") as fh:
        for arr in (state.omega, state.psi, state.u, state.v):
            fh.write(np.asfortranarray(arr, dtype="<f8").tobytes(order="F"))


def load_reference_state(kind: str = "jacobi") -> FlowState:
    path = JACOBI_REF_NPZ if kind == "jacobi" else EXACT_REF_NPZ
    if not path.exists():
        ensure_reference_states()
    data = np.load(path)
    return FlowState(data["omega"], data["psi"], data["u"], data["v"])


def ensure_reference_states(force: bool = False) -> dict[str, Any]:
    """Generate and cache both the Jacobi tol=1e-6 and Exact 2D DST-I reference states."""
    config = benchmark_config()
    info: dict[str, Any] = {}
    if force or not (JACOBI_REF_NPZ.exists() and JACOBI_REF_BIN.exists()):
        j_state, diags = run_numpy(config, BENCH_STEPS)
        total_iters = sum(d.psi_iterations for d in diags)
        _save_state_pair(
            j_state,
            JACOBI_REF_NPZ,
            JACOBI_REF_BIN,
            {"psi_iterations_total": total_iters, "steps": BENCH_STEPS, "tolerance": BENCH_TOLERANCE},
        )
        info["jacobi_psi_iterations_total"] = total_iters
    else:
        data = np.load(JACOBI_REF_NPZ)
        meta = json.loads(str(data["meta_json"]))
        info["jacobi_psi_iterations_total"] = meta["psi_iterations_total"]

    if force or not (EXACT_REF_NPZ.exists() and EXACT_REF_BIN.exists()):
        e_state = _solve_exact_dst_state(config, BENCH_STEPS)
        _save_state_pair(
            e_state,
            EXACT_REF_NPZ,
            EXACT_REF_BIN,
            {"solver": "exact_dst2d", "steps": BENCH_STEPS},
        )

    j_state = load_reference_state("jacobi")
    e_state = load_reference_state("exact")
    info["jacobi_vs_exact_errors"] = maximum_field_error(j_state, e_state)
    return info


if __name__ == "__main__":
    force = "--force" in sys.argv
    out = ensure_reference_states(force=force)
    print(json.dumps(out, indent=2))

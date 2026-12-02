"""Experiment 1: Long-horizon correctness audit across solvers.
Experiment 2: Direct comparison against the 2018 CFC raw archive (PfR14A1p00X8Y16n01).
"""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

import numpy as np

from opt_suite.science_eval import bootstrap_omp

bootstrap_omp(threads=6)

from opt_suite.science_eval import run_fast_science  # noqa: E402
from PythonCFC.pfi_solver import FlowState, SimulationConfig, make_grid, maximum_field_error  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = Path("/Users/thorn/Downloads/CFC-20261201T234158Z-1-001.zip")


def wall_metrics(state: FlowState, cfg: SimulationConfig, eta_target: float = 1.025) -> dict:
    grid = make_grid(cfg)
    j = int(round((eta_target - cfg.ymin) / grid.dy))
    vmu = state.u[:, j]
    # Upper surface: mu > 0 (index > nx//2 + 1)
    mid = (cfg.nx + 1) // 2
    upper_x = grid.x[mid:]
    upper_v = vmu[mid:]
    peak_idx = int(np.argmax(vmu))
    # Minimum on upper surface aft of the suction peak (mu > 1.0)
    aft_mask = grid.x > 1.0
    aft_v = vmu[aft_mask]
    aft_x = grid.x[aft_mask]
    min_idx = int(np.argmin(aft_v))
    neg = aft_x[aft_v < 0.0]
    return {
        "eta_actual": float(grid.y[j]),
        "peak_vmu": float(vmu[peak_idx]),
        "peak_mu": float(grid.x[peak_idx]),
        "min_upper_vmu": float(aft_v[min_idx]),
        "min_upper_mu": float(aft_x[min_idx]),
        "separated": bool(len(neg) > 0),
        "sep_mu_start": float(neg[0]) if len(neg) > 0 else None,
        "sep_mu_end": float(neg[-1]) if len(neg) > 0 else None,
    }


def run_experiment_1() -> dict:
    print("=== EXPERIMENT 1: Long-Horizon Correctness Audit (Re_M=100, A~=1.70, 201x401, dt=0.004, 15,000 steps) ===", flush=True)
    steps = 15000
    base_kw = dict(nx=199, my=399, reynolds=100.0, circulation=1.70, dt=0.004, boundary_layers=20)
    # Warmup JIT + FFTW
    _ = run_fast_science(SimulationConfig(**base_kw, tolerance=1e-6), 5, method="dst_thomas_fp64", check_stride=0)
    _ = run_fast_science(SimulationConfig(**base_kw, tolerance=1e-6), 5, method="dst_thomas_fp32_e0", check_stride=0)
    _ = run_fast_science(SimulationConfig(**base_kw, tolerance=1e-6), 5, method="jacobi", check_stride=0)

    cases = [
        ("dst_thomas_fp64", "dst_thomas_fp64", 1e-6),
        ("dst_thomas_fp32_e1", "dst_thomas_fp32_e1", 1e-6),
        ("dst_thomas_fp32_e0", "dst_thomas_fp32_e0", 1e-6),
        ("jacobi_tol1e-6", "jacobi", 1e-6),
        ("jacobi_tol1e-5", "jacobi", 1e-5),
    ]
    results = {}
    ref_state = None
    for name, method, tol in cases:
        cfg = SimulationConfig(**base_kw, tolerance=tol)
        out = run_fast_science(cfg, steps, method=method, check_stride=1000, steady_tol=0.0)
        st = out["state"]
        wm = wall_metrics(st, cfg, 1.025)
        if ref_state is None:
            ref_state = st
            errs = {k: 0.0 for k in ("omega", "psi", "u", "v")}
        else:
            errs = maximum_field_error(st, ref_state)
        rec = {
            "elapsed_s": round(out["elapsed_seconds"], 4),
            "ms_per_step": round(out["elapsed_seconds"] / steps * 1000.0, 4),
            "total_psi_iters": out["total_psi_iters"],
            "omtol": out["omtol"],
            "psitol": out["psitol"],
            "poisson_res": out["poisson_res"],
            "errs_vs_exact_fp64": errs,
            "wall_metrics": wm,
        }
        results[name] = rec
        print(
            f"  {name:20s} | {rec['elapsed_s']:6.2f}s ({rec['ms_per_step']:.3f} ms/st) | "
            f"iters={rec['total_psi_iters']:7d} | res={rec['poisson_res']:.2e} | "
            f"err(psi/om/u)={errs['psi']:.2e}/{errs['omega']:.2e}/{errs['u']:.2e} | "
            f"peak_Vmu={wm['peak_vmu']:.6f} min_Vmu={wm['min_upper_vmu']:+.6f} sep=[{wm['sep_mu_start']},{wm['sep_mu_end']}]",
            flush=True,
        )
    return results


def load_cfc_file(z: zipfile.ZipFile, name: str) -> tuple[FlowState, list[int], list[float]]:
    raw = z.read(name).decode("ascii")
    lines = raw.splitlines()
    nx2, my2 = 801, 1601
    out_in = [int(x) for x in lines[-2].split()[:10]]
    out_dp = [float(x) for x in lines[-1].split()[:18]]
    data_str = "\n".join(lines[: 4 * my2])
    vals = np.fromstring(data_str, sep=" ", count=4 * nx2 * my2)
    fsize = nx2 * my2
    fields = [vals[k * fsize : (k + 1) * fsize].reshape((nx2, my2), order="F").copy() for k in range(4)]
    return FlowState(*fields), out_in, out_dp


def run_experiment_2() -> dict:
    print("\n=== EXPERIMENT 2: Direct Comparison vs 2018 Raw Archive (PfR14A1p00X8Y16n01: 801x1601, Re=1400, A~=1.0, dt=0.0003) ===", flush=True)
    cfg = SimulationConfig(
        nx=799, my=1599, reynolds=1400.0, circulation=1.0, dt=0.0003, tolerance=1e-5, boundary_layers=80
    )
    with zipfile.ZipFile(ZIP_PATH) as z:
        st_p001, in_p001, dp_p001 = load_cfc_file(z, "CFC/PfR14A1p00X8Y16n01P001")
        st_final, in_final, dp_final = load_cfc_file(z, "CFC/PfR14A1p00X8Y16n01")

    wm_p001 = wall_metrics(st_p001, cfg, 1.025)
    wm_final = wall_metrics(st_final, cfg, 1.025)
    print(f"  2018 P001 (k=100k): OmTol={dp_p001[1]:.3e}, PsiTol={dp_p001[2]:.3e}, peak_Vmu(1.025)={wm_p001['peak_vmu']:.6f}, min_upper={wm_p001['min_upper_vmu']:.6f}", flush=True)
    print(f"  2018 Final(k=900k): OmTol={dp_final[1]:.3e}, PsiTol={dp_final[2]:.3e}, peak_Vmu(1.025)={wm_final['peak_vmu']:.6f}, min_upper={wm_final['min_upper_vmu']:.6f}", flush=True)

    # 2A: Warmup 801x1601 plans + verify 1 step of jacobi(tol=1e-5) from k=900k matches archive's OmTol/PsiTol!
    _ = run_fast_science(cfg, 2, st_final, method="dst_thomas_fp64", check_stride=0)
    out_j1 = run_fast_science(cfg, 1, st_final, method="jacobi", check_stride=1)
    print(
        f"  1 step Jacobi(tol=1e-5) from 2018 k=900k: iters={out_j1['total_psi_iters']}, "
        f"OmTol={out_j1['omtol']:.3e} (archive: {dp_final[1]:.3e}), "
        f"PsiTol={out_j1['psitol']:.3e} (archive: {dp_final[2]:.3e}), "
        f"time={out_j1['elapsed_seconds']*1000:.2f}ms",
        flush=True,
    )

    # 2B: Measure dst_thomas_fp64 speed on 801x1601 & relax 2018 k=900k with exact Poisson for 5,000 steps!
    out_relax = run_fast_science(cfg, 5000, st_final, method="dst_thomas_fp64", check_stride=1000)
    st_relaxed = out_relax["state"]
    errs_relax = maximum_field_error(st_relaxed, st_final)
    wm_relaxed = wall_metrics(st_relaxed, cfg, 1.025)
    print(
        f"  5,000 steps exact DST-Thomas from 2018 k=900k: {out_relax['elapsed_seconds']:.2f}s "
        f"({out_relax['elapsed_seconds']/5000*1000:.2f} ms/step), OmTol={out_relax['omtol']:.3e}, "
        f"res={out_relax['poisson_res']:.2e}",
        flush=True,
    )
    print(f"    Shift from 2018 k=900k: {errs_relax}", flush=True)
    print(f"    Wall Vmu(1.025): peak={wm_relaxed['peak_vmu']:.6f} (2018: {wm_final['peak_vmu']:.6f}), min_upper={wm_relaxed['min_upper_vmu']:.6f} (2018: {wm_final['min_upper_vmu']:.6f})", flush=True)

    # 2C: Compare starting fresh from k=0 (initial_state) on 801x1601 with exact DST-Thomas for 25,000 steps (t=7.5)
    # vs 2018 k=900k (t=270)! Wait: also check how quickly exact DST-Thomas converges from k=0 on 801x1601!
    t_fresh0 = time.perf_counter()
    st_cur = None
    traj = []
    for chunk_idx in range(1, 7):
        out_c = run_fast_science(cfg, 5000, st_cur, method="dst_thomas_fp64", check_stride=1000)
        st_cur = out_c["state"]
        k_now = chunk_idx * 5000
        e_vs_2018 = maximum_field_error(st_cur, st_final)
        e_vs_rel = maximum_field_error(st_cur, st_relaxed)
        wm_c = wall_metrics(st_cur, cfg, 1.025)
        rec_c = {
            "k": k_now,
            "t": round(k_now * cfg.dt, 3),
            "omtol": out_c["omtol"],
            "psitol": out_c["psitol"],
            "peak_vmu": wm_c["peak_vmu"],
            "min_upper_vmu": wm_c["min_upper_vmu"],
            "err_vs_2018_final": e_vs_2018,
            "err_vs_relaxed": e_vs_rel,
            "chunk_s": round(out_c["elapsed_seconds"], 2),
        }
        traj.append(rec_c)
        print(
            f"  Fresh DST-Thomas k={k_now:6d} (t={rec_c['t']:5.1f}, {rec_c['chunk_s']:5.1f}s): "
            f"OmTol={rec_c['omtol']:.2e} peak_Vmu={wm_c['peak_vmu']:.6f} | "
            f"err_u vs 2018_final={e_vs_2018['u']:.3e} vs relaxed={e_vs_rel['u']:.3e} | "
            f"err_psi vs 2018_final={e_vs_2018['psi']:.3e} vs relaxed={e_vs_rel['psi']:.3e}",
            flush=True,
        )

    return {
        "archive_p001": {"k": in_p001[2], "omtol": dp_p001[1], "psitol": dp_p001[2], "wall_metrics": wm_p001},
        "archive_final": {"k": in_final[2], "omtol": dp_final[1], "psitol": dp_final[2], "wall_metrics": wm_final},
        "jacobi_1step_from_final": {
            "iters": out_j1["total_psi_iters"],
            "omtol": out_j1["omtol"],
            "psitol": out_j1["psitol"],
        },
        "relaxed_5k_from_final": {
            "elapsed_s": out_relax["elapsed_seconds"],
            "ms_per_step": out_relax["elapsed_seconds"] / 5000 * 1000.0,
            "omtol": out_relax["omtol"],
            "poisson_res": out_relax["poisson_res"],
            "errs_vs_2018_final": errs_relax,
            "wall_metrics": wm_relaxed,
        },
        "fresh_dst_trajectory": traj,
        "fresh_total_s": time.perf_counter() - t_fresh0,
    }


def main() -> None:
    res1 = run_experiment_1()
    res2 = run_experiment_2()
    out_path = ROOT / "build" / "audit_and_archive_results.json"
    out_path.write_text(json.dumps({"experiment_1": res1, "experiment_2": res2}, indent=2))
    print(f"\nSaved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()

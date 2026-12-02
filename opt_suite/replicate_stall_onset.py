"""Replicate landmark results from Morris & Rusak (JFM 2013, 'Stall Onset.pdf'):
- Part A: Re_M = 100 stall onset (A~_s = 1.76) and hysteresis loop (1.72..1.76, Figs. 4, 5, 10, 12, 19)
- Part B: Re_M = 200 (A~_s = 1.62) and Re_M = 300 (A~_s = 1.55, limit Re_M, Figs. 20, 21, 28)
- Part C: Re_M = 700 steady -> unsteady vortex shedding -> stall onset (A~_s ~ 1.85-1.88) & FFT dominant frequency (Figs. 6, 8, 23, 24, 27, 28)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from opt_suite.science_eval import bootstrap_omp

bootstrap_omp(threads=6)

from opt_suite.science_eval import run_fast_science  # noqa: E402
from PythonCFC.pfi_solver import FlowState, SimulationConfig, make_grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def wall_metrics(state: FlowState, cfg: SimulationConfig, eta_target: float = 1.025) -> dict:
    grid = make_grid(cfg)
    j = int(round((eta_target - cfg.ymin) / grid.dy))
    vmu = state.u[:, j]
    peak_idx = int(np.argmax(vmu))
    aft_mask = grid.x > 1.0
    aft_v = vmu[aft_mask]
    aft_x = grid.x[aft_mask]
    min_idx = int(np.argmin(aft_v))
    neg = aft_x[aft_v < 0.0]
    return {
        "eta": float(grid.y[j]),
        "peak_vmu": float(vmu[peak_idx]),
        "peak_mu": float(grid.x[peak_idx]),
        "min_upper_vmu": float(aft_v[min_idx]),
        "min_upper_mu": float(aft_x[min_idx]),
        "separated": bool(len(neg) > 0),
        "sep_mu_start": float(neg[0]) if len(neg) > 0 else None,
        "sep_mu_end": float(neg[-1]) if len(neg) > 0 else None,
    }


def part_a_re100() -> dict:
    print("\n=== PART A: Re_M = 100 Stall Onset & Hysteresis Loop (201x401, dt=0.004) ===", flush=True)
    dt = 0.004
    asc_A = [0.0, 1.0, 1.2, 1.6, 1.65, 1.70, 1.72, 1.73, 1.74, 1.75, 1.76, 1.77, 1.80]
    desc_A = [1.77, 1.76, 1.75, 1.74, 1.73, 1.72, 1.71, 1.70, 1.65]

    asc_rows = []
    st: FlowState | None = None
    for A in asc_A:
        cfg = SimulationConfig(nx=199, my=399, reynolds=100.0, circulation=A, dt=dt, boundary_layers=20)
        max_steps = 150000 if (1.71 <= A <= 1.78) else 100000
        out = run_fast_science(cfg, max_steps, st, method="dst_thomas_fp64", check_stride=2000, steady_tol=2e-7)
        st = out["state"]
        wm = wall_metrics(st, cfg, 1.025)
        rec = {
            "A": A,
            "steps": out["completed_steps"],
            "elapsed_s": round(out["elapsed_seconds"], 2),
            "omtol": out["omtol"],
            "psitol": out["psitol"],
            **wm,
        }
        asc_rows.append(rec)
        print(
            f"  [ASC ] A~={A:4.2f} | steps={rec['steps']:6d} ({rec['elapsed_s']:5.2f}s) | OmTol={rec['omtol']:.1e} | "
            f"peak_Vmu={wm['peak_vmu']:.5f} | min_upper_Vmu={wm['min_upper_vmu']:+.5f} | sep=[{wm['sep_mu_start']},{wm['sep_mu_end']}]",
            flush=True,
        )

    desc_rows = []
    for A in desc_A:
        cfg = SimulationConfig(nx=199, my=399, reynolds=100.0, circulation=A, dt=dt, boundary_layers=20)
        max_steps = 150000 if (1.70 <= A <= 1.77) else 100000
        out = run_fast_science(cfg, max_steps, st, method="dst_thomas_fp64", check_stride=2000, steady_tol=2e-7)
        st = out["state"]
        wm = wall_metrics(st, cfg, 1.025)
        rec = {
            "A": A,
            "steps": out["completed_steps"],
            "elapsed_s": round(out["elapsed_seconds"], 2),
            "omtol": out["omtol"],
            "psitol": out["psitol"],
            **wm,
        }
        desc_rows.append(rec)
        print(
            f"  [DESC] A~={A:4.2f} | steps={rec['steps']:6d} ({rec['elapsed_s']:5.2f}s) | OmTol={rec['omtol']:.1e} | "
            f"peak_Vmu={wm['peak_vmu']:.5f} | min_upper_Vmu={wm['min_upper_vmu']:+.5f} | sep=[{wm['sep_mu_start']},{wm['sep_mu_end']}]",
            flush=True,
        )
    return {"ascending": asc_rows, "descending": desc_rows}


def part_b_re200_re300() -> dict:
    out_all = {}
    for re_m, dt, a_vals in [
        (200.0, 0.002, [1.40, 1.50, 1.56, 1.60, 1.62, 1.64, 1.65]),
        (300.0, 0.0015, [1.35, 1.45, 1.48, 1.50, 1.54, 1.55, 1.56, 1.60]),
    ]:
        print(f"\n=== PART B: Re_M = {int(re_m)} Stall Onset Sweep (201x401, dt={dt}) ===", flush=True)
        rows = []
        st: FlowState | None = None
        for A in a_vals:
            cfg = SimulationConfig(nx=199, my=399, reynolds=re_m, circulation=A, dt=dt, boundary_layers=20)
            grid = make_grid(cfg)
            i_probe = int(round((6.0 - cfg.xmin) / grid.dx))
            j_probe = int(round((1.025 - cfg.ymin) / grid.dy))
            out = run_fast_science(
                cfg,
                40000,
                st,
                method="dst_thomas_fp64",
                probe_ij=(i_probe, j_probe),
                check_stride=1000,
                steady_tol=5e-7,
            )
            st = out["state"]
            wm = wall_metrics(st, cfg, 1.025)
            probe = out["probe"]
            tail = probe[-min(10000, len(probe)) :]
            unsteady_rms = float(np.std(tail))
            rec = {
                "A": A,
                "steps": out["completed_steps"],
                "elapsed_s": round(out["elapsed_seconds"], 2),
                "omtol": out["omtol"],
                "unsteady_rms_mu6": unsteady_rms,
                **wm,
            }
            rows.append(rec)
            print(
                f"  Re={int(re_m)} A~={A:4.2f} | steps={rec['steps']:5d} ({rec['elapsed_s']:4.2f}s) | "
                f"OmTol={rec['omtol']:.1e} | rms(mu=6)={unsteady_rms:.2e} | "
                f"peak_Vmu={wm['peak_vmu']:.5f} | min_upper_Vmu={wm['min_upper_vmu']:+.5f}",
                flush=True,
            )
        out_all[f"Re_{int(re_m)}"] = rows
    return out_all


def part_c_re700() -> dict:
    print("\n=== PART C: Re_M = 700 Unsteady Shedding, FFT Spectrum & Stall Onset (201x401, dt=0.0006) ===", flush=True)
    dt = 0.0006
    a_vals = [1.30, 1.40, 1.50, 1.70, 1.80, 1.90, 2.00]
    rows = []
    st: FlowState | None = None
    for A in a_vals:
        cfg = SimulationConfig(nx=199, my=399, reynolds=700.0, circulation=A, dt=dt, boundary_layers=20)
        grid = make_grid(cfg)
        i_probe = int(round((6.0 - cfg.xmin) / grid.dx))
        j_probe = int(round((1.025 - cfg.ymin) / grid.dy))

        if A <= 1.40:
            out = run_fast_science(
                cfg, 50000, st, method="dst_thomas_fp64", probe_ij=(i_probe, j_probe), check_stride=2000, steady_tol=1e-6
            )
            st = out["state"]
            probe_tail = out["probe"][-min(20000, len(out["probe"])) :]
            peak_vmu_mean = wall_metrics(st, cfg, 1.025)["peak_vmu"]
            min_vmu_mean = wall_metrics(st, cfg, 1.025)["min_upper_vmu"]
            elapsed = out["elapsed_seconds"]
            total_steps = out["completed_steps"]
        else:
            # Spinup 40,000 steps (t=24), then sample 80,000 steps (t=48) averaging peak V_mu across 16 snapshots
            out_spin = run_fast_science(cfg, 40000, st, method="dst_thomas_fp64", check_stride=0)
            st = out_spin["state"]
            elapsed = out_spin["elapsed_seconds"]
            total_steps = 40000
            probes = []
            vmu_accum = np.zeros(cfg.nx + 2, dtype=np.float64)
            n_snaps = 16
            chunk = 5000
            for _ in range(n_snaps):
                out_s = run_fast_science(
                    cfg, chunk, st, method="dst_thomas_fp64", probe_ij=(i_probe, j_probe), check_stride=0
                )
                st = out_s["state"]
                elapsed += out_s["elapsed_seconds"]
                total_steps += chunk
                probes.append(out_s["probe"])
                vmu_accum += st.u[:, j_probe]
            probe_tail = np.concatenate(probes)
            vmu_mean = vmu_accum / n_snaps
            peak_vmu_mean = float(np.max(vmu_mean))
            min_vmu_mean = float(np.min(vmu_mean[grid.x > 1.0]))

        sig = probe_tail - np.mean(probe_tail)
        rms = float(np.std(sig))
        f_dom_cycles = 0.0
        f_dom_2pi = 0.0
        if rms > 1e-4:
            # FFT with Hann window
            n = len(sig)
            win = np.hanning(n)
            spec = np.abs(np.fft.rfft(sig * win)) ** 2
            freqs = np.fft.rfftfreq(n, d=dt)  # cycles per unit t*
            # Ignore DC and ultra-low drift (< 0.005)
            mask = freqs >= 0.005
            f_dom_cycles = float(freqs[mask][int(np.argmax(spec[mask]))])
            f_dom_2pi = float(2.0 * math.pi * f_dom_cycles)

        rec = {
            "A": A,
            "steps": total_steps,
            "elapsed_s": round(elapsed, 2),
            "peak_vmu_mean": peak_vmu_mean,
            "min_upper_vmu_mean": min_vmu_mean,
            "unsteady_rms_mu6": rms,
            "f_dominant_cycles_per_t": f_dom_cycles,
            "f_dominant_2pi": f_dom_2pi,
        }
        rows.append(rec)
        print(
            f"  Re=700 A~={A:4.2f} | steps={total_steps:6d} ({rec['elapsed_s']:5.2f}s) | "
            f"peak_Vmu(mean)={peak_vmu_mean:.5f} | min_Vmu(mean)={min_vmu_mean:+.5f} | "
            f"rms(mu=6)={rms:.4f} | f_dom={f_dom_cycles:.4f} (2pi*f={f_dom_2pi:.4f})",
            flush=True,
        )
    return {"Re_700": rows}


def main() -> None:
    t0 = time.perf_counter()
    # Warmup JIT + FFTW once
    _ = run_fast_science(
        SimulationConfig(nx=199, my=399, reynolds=100.0, circulation=0.0, dt=0.004, boundary_layers=20),
        5,
        method="dst_thomas_fp64",
        check_stride=0,
    )
    res_a = part_a_re100()
    res_b = part_b_re200_re300()
    res_c = part_c_re700()
    total_s = time.perf_counter() - t0
    out_path = ROOT / "build" / "stall_onset_replication.json"
    out_path.write_text(
        json.dumps(
            {"total_elapsed_seconds": total_s, "re100": res_a, "re200_re300": res_b, "re700": res_c},
            indent=2,
        )
    )
    print(f"\nCompleted full Stall Onset JFM 2013 replication in {total_s:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

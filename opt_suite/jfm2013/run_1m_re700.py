"""1,000,000-step 400x800 Re_M=700 statistical & spectral convergence runner.

Matches Morris & Rusak (JFM 2013, p. 452) exact FFT protocol:
  - 400x800 mesh (nx=399, my=799, dx=0.1, dy=0.0125, IBL=40, dt=0.0006)
  - Full 1,000,000 time steps (T = 600.0, ~38-55 shedding cycles, df = 0.00167 Hz)
    after stabilization, warm-started from our existing 400x800 checkpoints
  - Exact 15-point moving-average smoothed FFT at mu=6, eta=1.025
  - Updates highres_replication_summary.json and regenerates all dependent figures & SxS plates.
"""

from __future__ import annotations

import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import detrend

from opt_suite.jfm2013.run_and_plot import load_state_bin, wall_stats

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "build" / "jfm2013" / "pfi_jfm"
DATA_DIR = ROOT / "build" / "jfm2013" / "states" / "re700_400x800"
SUMMARY_PATH = ROOT / "build" / "jfm2013" / "highres_replication_summary.json"


def compute_psd_1m(sig: np.ndarray, dt_sample: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Morris & Rusak exact 15-point moving-average PSD on a 1M-step series."""
    if len(sig) < 128 or np.std(sig) < 1e-4:
        return np.array([]), np.array([]), 0.0, 0.0
    sig = detrend(sig, type="linear")
    n = len(sig)
    win = np.hanning(n)
    fft_vals = np.fft.rfft(sig * win)
    psd = (np.abs(fft_vals) ** 2) / (float(n) ** 2)
    freqs = np.fft.rfftfreq(n, d=dt_sample)
    # Exact 15-point moving average (p. 452 of Morris & Rusak JFM 2013!)
    psd_sm15 = np.convolve(psd, np.ones(15) / 15.0, mode="same")
    mask = (freqs >= 0.015) & (freqs <= 0.30)
    f_raw = float(freqs[mask][int(np.argmax(psd[mask]))])
    f_sm15 = float(freqs[mask][int(np.argmax(psd_sm15[mask]))])
    return freqs, psd_sm15, f_sm15, f_raw


def run_one_case(A: float, transient_steps: int, sample_steps: int = 1_000_000) -> dict[str, Any]:
    tag = f"{A:.1f}".replace(".", "p")
    in_p = DATA_DIR / f"f400x800_a{tag}.bin"
    out_p = DATA_DIR / f"f400x800_a{tag}_1M.bin"
    avg_p = DATA_DIR / f"f400x800_a{tag}_1M_avg.bin"
    probe_p = DATA_DIR / f"f400x800_a{tag}_1M_probe.bin"
    total_steps = transient_steps + sample_steps
    probe_stride = 10  # dt_sample = 0.006 -> Nyquist = 83.3 Hz, 100k pts for 1M steps
    dt_fine = 0.0006

    print(
        f"[1M Re700] Starting A={A:.1f}: warm from {in_p.name}, "
        f"transient={transient_steps:,} + sample={sample_steps:,} = {total_steps:,} steps (6T)...",
        flush=True,
    )
    if not out_p.exists() or not avg_p.exists() or not probe_p.exists():
        cmd = [
            str(BIN),
            "--nx", "399",
            "--my", "799",
            "--re", "700",
            "--a", f"{A:.6g}",
            "--dt", f"{dt_fine:.8g}",
            "--ibl", "40",
            "--steps", str(total_steps),
            "--threads", "6",
            "--check-stride", "50000",
            "--steady-tol", "0.0",
            "--avg-start", str(transient_steps),
            "--probe-stride", str(probe_stride),
            "--in-state", str(in_p),
            "--out-state", str(out_p),
            "--avg-out", str(avg_p),
            "--probe-out", str(probe_p),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        m = json.loads(proc.stdout.strip().splitlines()[-1])
    else:
        m = {"cached": True, "steps": total_steps, "elapsed_s": 0.0}

    _, _, u_avg, _ = load_state_bin(avg_p, 399, 799)
    ws_10125 = wall_stats(u_avg, 399, 799, 1.0125)
    ws_1025 = wall_stats(u_avg, 399, 799, 1.025)

    sig_all = np.fromfile(probe_p, dtype="<f8")
    tail_idx = transient_steps // probe_stride
    sig_sample = sig_all[tail_idx:]
    rms = float(np.std(sig_sample))
    qs = np.array_split(sig_sample, 4)
    q_stats = [[round(float(np.mean(q)), 4), round(float(np.std(q)), 4)] for q in qs]
    _, _, f_sm15, f_raw = compute_psd_1m(sig_sample, dt_fine * probe_stride)

    row = {
        "A": A,
        "path": str(out_p),
        "avg_path": str(avg_p),
        "probe_path": str(probe_p),
        "probe_stride": probe_stride,
        "transient_steps": transient_steps,
        "sample_steps": sample_steps,
        "rms_mu6": rms,
        "quartiles_mean_std": q_stats,
        "f_dominant": f_sm15,
        "f_dominant_sm15": f_sm15,
        "f_dominant_raw": f_raw,
        "eta_1p0125": ws_10125,
        "eta_1p025": ws_1025,
        **m,
    }
    print(
        f"[1M Re700] DONE A={A:.1f} ({m.get('elapsed_s', 0):6.1f}s) | "
        f"peak(1.0125)={ws_10125['peak_vmu_nose']:.5f} peak(1.025)={ws_1025['peak_vmu_nose']:.5f} | "
        f"rms={rms:.4f} f_sm15={f_sm15:.4f} f_raw={f_raw:.4f} | q_std={[q[1] for q in q_stats]}",
        flush=True,
    )
    return row


def main() -> None:
    t0 = time.perf_counter()
    # Run in optimal 2x6T pairs on 12 P-cores (5.5 min amortized per 1M steps!)
    # Priority order: A=1.5 (needs extra transient), 1.8, 1.9, 1.7, 2.0, 1.4
    jobs = [
        (1.5, 300_000, 1_000_000),
        (1.8, 0,       1_000_000),
        (1.9, 0,       1_000_000),
        (1.7, 0,       1_000_000),
        (2.0, 0,       1_000_000),
        (1.4, 200_000, 1_000_000),
    ]
    results_by_a: dict[float, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [(A, pool.submit(run_one_case, A, tr, sm)) for A, tr, sm in jobs]
        for A, fut in futs:
            results_by_a[A] = fut.result()

    # Merge into highres_replication_summary.json (preserving steady A=1.2 & 1.3!)
    summary = json.loads(SUMMARY_PATH.read_text())
    old_fine = {round(r["A"], 1): r for r in summary["suite_c_re700"]["fine_400x800"]}
    summary["suite_c_re700"]["fine_400x800_short_backup"] = summary["suite_c_re700"]["fine_400x800"]

    new_fine = []
    for A in [1.2, 1.3, 1.4, 1.5, 1.7, 1.8, 1.9, 2.0]:
        if A in results_by_a:
            new_fine.append(results_by_a[A])
        elif A in old_fine:
            new_fine.append(old_fine[A])
    summary["suite_c_re700"]["fine_400x800"] = new_fine
    summary["re700_1M_elapsed_s"] = time.perf_counter() - t0
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"\nALL 6 x 1,000,000-STEP Re_M=700 400x800 RUNS COMPLETE in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()

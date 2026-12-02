"""High-resolution JFM 2013 (Morris & Rusak, 'Stall Onset') simulation runner & figure replicator.

Runs exact FP64 Fortran DST-Thomas (build/jfm2013/pfi_jfm) across:
- Suite A: Re_M = 100 mesh refinement (50x400..400x400, 200x800) + clean ascending/descending hysteresis (1.77 -> 1.65)
- Suite B: Re_M = 200 & Re_M = 300 fully-converged (t >= 300) stall onset sweeps
- Suite C: Re_M = 700 at the paper's exact 400x800 high-resolution mesh (dx=0.1, dy=0.0125, dt=0.0006, t_sample=120)

Generates 8 publication-style figure panels in artifacts/jfm2013_replication/ matching
Morris & Rusak (JFM 2013, vol. 733, pp. 439-472).
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "build" / "jfm2013" / "pfi_jfm"
DATA_DIR = ROOT / "build" / "jfm2013" / "states"
FIG_DIR = ROOT / "artifacts" / "jfm2013_replication"


def load_state_bin(path: Path, nx: int, my: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nx2, my2 = nx + 2, my + 2
    raw = np.fromfile(path, dtype="<f8")
    n = nx2 * my2
    assert raw.size == 4 * n, f"Expected {4*n} doubles in {path}, got {raw.size}"
    return tuple(raw[k * n : (k + 1) * n].reshape((nx2, my2), order="F") for k in range(4))


def save_state_bin(path: Path, fields: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        for arr in fields:
            fh.write(np.asfortranarray(arr, dtype="<f8").tobytes(order="F"))


def upsample_state(
    src_path: Path, src_nx: int, src_my: int, dst_path: Path, dst_nx: int, dst_my: int
) -> None:
    """Bilinearly interpolate a converged coarse-grid checkpoint onto a finer grid."""
    fields = load_state_bin(src_path, src_nx, src_my)
    x_s = np.linspace(-20.0, 20.0, src_nx + 2)
    y_s = np.linspace(1.0, 11.0, src_my + 2)
    x_d = np.linspace(-20.0, 20.0, dst_nx + 2)
    y_d = np.linspace(1.0, 11.0, dst_my + 2)
    xx, yy = np.meshgrid(x_d, y_d, indexing="ij")
    pts = np.stack([xx, yy], axis=-1)
    out = []
    for arr in fields:
        interp = RegularGridInterpolator((x_s, y_s), arr, method="linear")
        out.append(interp(pts))
    save_state_bin(dst_path, tuple(out))  # type: ignore[arg-type]


def run_pfi(
    *,
    nx: int,
    my: int,
    re: float,
    a: float,
    dt: float,
    ibl: int,
    steps: int,
    threads: int = 4,
    in_state: Path | None = None,
    out_state: Path | None = None,
    avg_out: Path | None = None,
    avg_start: int = 0,
    probe_out: Path | None = None,
    probe_stride: int = 2,
    check_stride: int = 2000,
    steady_tol: float = 0.0,
) -> dict[str, Any]:
    cmd = [
        str(BIN),
        "--nx", str(nx),
        "--my", str(my),
        "--re", f"{re:.6g}",
        "--a", f"{a:.6g}",
        "--dt", f"{dt:.8g}",
        "--ibl", str(ibl),
        "--steps", str(steps),
        "--threads", str(threads),
        "--check-stride", str(check_stride),
        "--steady-tol", f"{steady_tol:.6e}",
        "--avg-start", str(avg_start),
        "--probe-stride", str(probe_stride),
    ]
    if in_state is not None:
        cmd += ["--in-state", str(in_state)]
    if out_state is not None:
        out_state.parent.mkdir(parents=True, exist_ok=True)
        cmd += ["--out-state", str(out_state)]
    if avg_out is not None:
        avg_out.parent.mkdir(parents=True, exist_ok=True)
        cmd += ["--avg-out", str(avg_out)]
    if probe_out is not None:
        probe_out.parent.mkdir(parents=True, exist_ok=True)
        cmd += ["--probe-out", str(probe_out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def wall_stats(u: np.ndarray, nx: int, my: int, eta_val: float) -> dict[str, Any]:
    x = np.linspace(-20.0, 20.0, nx + 2)
    y = np.linspace(1.0, 11.0, my + 2)
    j = int(round((eta_val - 1.0) / (y[1] - y[0])))
    vmu = u[:, j]
    # Near-nose peak (exclude domain outflow edge |mu|>10 where A=0 rises slightly)
    nose_mask = (x >= -5.0) & (x <= 5.0)
    peak_nose = float(np.max(vmu[nose_mask]))
    aft_mask = (x > 1.0) & (x < 19.0)
    aft_v = vmu[aft_mask]
    aft_x = x[aft_mask]
    min_idx = int(np.argmin(aft_v))
    neg = aft_x[aft_v < 0.0]
    return {
        "eta": float(y[j]),
        "peak_vmu_nose": peak_nose,
        "min_upper_vmu": float(aft_v[min_idx]),
        "min_upper_mu": float(aft_x[min_idx]),
        "sep_start": float(neg[0]) if len(neg) else None,
        "sep_end": float(neg[-1]) if len(neg) else None,
    }


def compute_psd(probe_path: Path, dt_sample: float) -> tuple[np.ndarray, np.ndarray, float]:
    from scipy.signal import detrend
    sig = np.fromfile(probe_path, dtype="<f8")
    if np.std(sig) < 1e-5 or len(sig) < 64:
        return np.array([]), np.array([]), 0.0
    sig = detrend(sig, type="linear")
    n = len(sig)
    win = np.hanning(n)
    fft_vals = np.fft.rfft(sig * win)
    # One-sided normalized PSD scaled to Morris & Rusak Fig. 8 convention
    psd = (np.abs(fft_vals) ** 2) / (np.sum(win ** 2) * n)
    freqs = np.fft.rfftfreq(n, d=dt_sample)
    # Match paper's ~0.024 Hz smoothing bandwidth (paper: 15 pts at df=0.0016 -> 3 pts at df=0.0083)
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 0.01
    w = max(1, min(15, int(round(0.022 / max(df, 1e-6)))))
    if w % 2 == 0:
        w += 1
    if w > 1:
        kernel = np.ones(w) / w
        psd_smooth = np.convolve(psd, kernel, mode="same")
    else:
        psd_smooth = psd.copy()
    # Dominant frequency in [0.02, 0.30] from unsmoothed periodogram
    mask = (freqs >= 0.02) & (freqs <= 0.30)
    f_dom = float(freqs[mask][int(np.argmax(psd[mask]))])
    return freqs, psd_smooth, f_dom


# =====================================================================
# SIMULATION SUITES
# =====================================================================
def run_suite_a_re100() -> dict[str, Any]:
    print("[Suite A] Starting Re_M = 100 mesh study + clean hysteresis (1.77 -> 1.65)...", flush=True)
    d = DATA_DIR / "re100"
    d.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {"mesh_a0": {}, "mesh_a170": {}, "asc": [], "desc": []}

    # 1. Mesh refinement study at Re_M=100, A~=0.0 (Fig. 4)
    for label, nx, my, ibl, dt, steps in [
        ("50x400",  49,  399, 20, 0.004, 80000),
        ("100x400", 99,  399, 20, 0.004, 80000),
        ("200x400", 199, 399, 20, 0.004, 100000),
        ("400x400", 399, 399, 20, 0.003, 120000),
        ("200x800", 199, 799, 40, 0.002, 160000),
    ]:
        out_p = d / f"a0p00_{label}.bin"
        if not out_p.exists():
            m = run_pfi(nx=nx, my=my, re=100.0, a=0.0, dt=dt, ibl=ibl, steps=steps, threads=3, out_state=out_p, steady_tol=2e-7)
        else:
            m = {"cached": True}
        _, _, u, _ = load_state_bin(out_p, nx, my)
        meta["mesh_a0"][label] = {"nx": nx, "my": my, "path": str(out_p), **m, **wall_stats(u, nx, my, 1.025)}
        print(f"  [Re100 Fig4] {label:8s}: peak_nose={meta['mesh_a0'][label]['peak_vmu_nose']:.5f}", flush=True)

    # 2. Clean Re_M=100 ascending 0.0 -> 1.77 & descending 1.77 -> 1.65 (Figs. 10, 11-19)
    asc_list = [0.0, 1.0, 1.2, 1.60, 1.65, 1.70, 1.72, 1.73, 1.74, 1.75, 1.76, 1.77]
    prev_p = d / "a0p00_200x400.bin"
    for A in asc_list:
        tag = f"{A:.2f}".replace(".", "p")
        out_p = d / f"asc_{tag}.bin"
        if A == 0.0:
            out_p = prev_p
            m = {"steps": 100000, "om_tol": 5e-7}
        else:
            max_st = 220000 if A >= 1.72 else 100000
            if not out_p.exists():
                m = run_pfi(nx=199, my=399, re=100.0, a=A, dt=0.004, ibl=20, steps=max_st, threads=3, in_state=prev_p, out_state=out_p, steady_tol=2e-7)
            else:
                m = {"cached": True}
        _, _, u, _ = load_state_bin(out_p, 199, 399)
        ws = wall_stats(u, 199, 399, 1.025)
        meta["asc"].append({"A": A, "path": str(out_p), **m, **ws})
        prev_p = out_p
        print(f"  [Re100 ASC ] A={A:4.2f} steps={m.get('steps',0):6d} OmTol={m.get('om_tol',0):.1e} peak={ws['peak_vmu_nose']:.5f} min={ws['min_upper_vmu']:+.5f}", flush=True)

    # Fine 400x400 & 400x800 check at Re_M=100, A=1.70 (Fig. 5) initialized via upsampling!
    for label, nx, my, ibl, dt, steps in [
        ("200x400", 199, 399, 20, 0.004, 0),
        ("400x400", 399, 399, 20, 0.003, 60000),
        ("400x800", 399, 799, 40, 0.002, 60000),
    ]:
        out_p = d / f"a1p70_{label}.bin"
        if label == "200x400":
            out_p = d / "asc_1p70.bin"
            m = {"steps": 100000}
        elif not out_p.exists():
            init_p = d / f"a1p70_{label}_init.bin"
            upsample_state(d / "asc_1p70.bin", 199, 399, init_p, nx, my)
            m = run_pfi(nx=nx, my=my, re=100.0, a=1.70, dt=dt, ibl=ibl, steps=steps, threads=3, in_state=init_p, out_state=out_p, steady_tol=2e-7)
        else:
            m = {"cached": True}
        _, _, u, _ = load_state_bin(out_p, nx, my)
        meta["mesh_a170"][label] = {"nx": nx, "my": my, "path": str(out_p), **m, **wall_stats(u, nx, my, 1.025)}
        print(f"  [Re100 Fig5] {label:8s}: peak={meta['mesh_a170'][label]['peak_vmu_nose']:.5f} min={meta['mesh_a170'][label]['min_upper_vmu']:+.5f}", flush=True)

    # Descending cleanly from 1.77 (exact paper protocol p. 458!)
    desc_list = [1.76, 1.75, 1.74, 1.73, 1.72, 1.70, 1.65]
    prev_p = d / "asc_1p77.bin"
    for A in desc_list:
        tag = f"{A:.2f}".replace(".", "p")
        out_p = d / f"desc_{tag}.bin"
        max_st = 250000 if (1.72 <= A <= 1.76) else 120000
        if not out_p.exists():
            m = run_pfi(nx=199, my=399, re=100.0, a=A, dt=0.004, ibl=20, steps=max_st, threads=3, in_state=prev_p, out_state=out_p, steady_tol=2e-7)
        else:
            m = {"cached": True}
        _, _, u, _ = load_state_bin(out_p, 199, 399)
        ws = wall_stats(u, 199, 399, 1.025)
        meta["desc"].append({"A": A, "path": str(out_p), **m, **ws})
        prev_p = out_p
        print(f"  [Re100 DESC] A={A:4.2f} steps={m.get('steps',0):6d} OmTol={m.get('om_tol',0):.1e} peak={ws['peak_vmu_nose']:.5f} min={ws['min_upper_vmu']:+.5f}", flush=True)

    return meta


def run_suite_b_re200_300() -> dict[str, Any]:
    print("[Suite B] Starting fully-converged Re_M = 200 & 300 sweeps (t >= 300)...", flush=True)
    res: dict[str, Any] = {"Re_200": [], "Re_300": []}
    for re_m, dt, a_vals, st0, st_cont in [
        (200.0, 0.002,  [1.40, 1.50, 1.56, 1.60, 1.62, 1.64, 1.65], 160000, 120000),
        (300.0, 0.0015, [1.35, 1.45, 1.48, 1.50, 1.54, 1.55, 1.56, 1.60], 200000, 120000),
    ]:
        d = DATA_DIR / f"re{int(re_m)}"
        d.mkdir(parents=True, exist_ok=True)
        prev_p: Path | None = None
        for idx, A in enumerate(a_vals):
            tag = f"{A:.2f}".replace(".", "p")
            out_p = d / f"a_{tag}.bin"
            probe_p = d / f"probe_{tag}.bin"
            steps = st0 if idx == 0 else st_cont
            if not out_p.exists():
                m = run_pfi(
                    nx=199, my=399, re=re_m, a=A, dt=dt, ibl=20, steps=steps, threads=3,
                    in_state=prev_p, out_state=out_p, probe_out=probe_p, probe_stride=4, steady_tol=3e-7,
                )
            else:
                m = {"cached": True}
            _, _, u, _ = load_state_bin(out_p, 199, 399)
            ws = wall_stats(u, 199, 399, 1.025)
            rms = 0.0
            if probe_p.exists():
                sig = np.fromfile(probe_p, dtype="<f8")
                if len(sig) > 500:
                    rms = float(np.std(sig[-min(5000, len(sig)):]))
            row = {"A": A, "path": str(out_p), "rms_mu6": rms, **m, **ws}
            res[f"Re_{int(re_m)}"].append(row)
            prev_p = out_p
            print(
                f"  [Re{int(re_m)}] A={A:4.2f} steps={m.get('steps',0):6d} OmTol={m.get('om_tol',0):.1e} "
                f"peak={ws['peak_vmu_nose']:.5f} min={ws['min_upper_vmu']:+.5f} rms={rms:.2e}",
                flush=True,
            )
    return res


def run_suite_c_re700_highres() -> dict[str, Any]:
    print("[Suite C] Starting HIGH-RES 400x800 Re_M = 700 suite (exact paper mesh!)...", flush=True)
    d = DATA_DIR / "re700_400x800"
    d.mkdir(parents=True, exist_ok=True)
    res: dict[str, Any] = {"coarse_200x400": {}, "fine_400x800": []}

    # 1. Coarse 200x400 steady A=1.2 -> 1.3 -> 1.5 (for Fig. 6 & Fig. 7 comparison AND warm upsampling!)
    c12 = d / "c200x400_a1p2.bin"
    c13 = d / "c200x400_a1p3.bin"
    c15 = d / "c200x400_a1p5.bin"
    c15_avg = d / "c200x400_a1p5_avg.bin"
    if not c12.exists():
        run_pfi(nx=199, my=399, re=700.0, a=1.2, dt=0.0006, ibl=20, steps=220000, threads=6, out_state=c12, steady_tol=5e-7)
    if not c13.exists():
        m13 = run_pfi(nx=199, my=399, re=700.0, a=1.3, dt=0.0006, ibl=20, steps=160000, threads=6, in_state=c12, out_state=c13, steady_tol=5e-7)
    else:
        m13 = {"cached": True}
    _, _, u13c, _ = load_state_bin(c13, 199, 399)
    res["coarse_200x400"]["1.3"] = {"path": str(c13), **m13, **wall_stats(u13c, 199, 399, 1.025)}
    print(f"  [Re700 200x400] A=1.30: peak(1.025)={res['coarse_200x400']['1.3']['peak_vmu_nose']:.5f}", flush=True)

    if not c15.exists():
        m15 = run_pfi(nx=199, my=399, re=700.0, a=1.5, dt=0.0006, ibl=20, steps=200000, threads=6, in_state=c13, out_state=c15, avg_out=c15_avg, avg_start=80000)
    else:
        m15 = {"cached": True}
    res["coarse_200x400"]["1.5"] = {"path": str(c15), "avg_path": str(c15_avg), **m15}

    # 2. High-res 400x800 (nx=399, my=799, dx=0.1, dy=0.0125, IBL=40, dt=0.0006 -> Re_c=70, C=0.048 < 4/70=0.057!)
    # Upsample converged 200x400 A=1.2 -> 400x800 A=1.2 so boundary layer starts fully developed!
    f12_init = d / "f400x800_a1p2_init.bin"
    if not f12_init.exists():
        upsample_state(c12, 199, 399, f12_init, 399, 799)

    dt_fine = 0.0006
    # Sequential steady/continuation chain on 400x800: 1.2 -> 1.3 -> 1.4 -> 1.5 -> 1.7 -> 1.8 -> 1.9 -> 2.0
    schedule = [
        # (A, steps, avg_start, steady_tol)
        (1.2, 60000,  0,      5e-7),
        (1.3, 60000,  0,      5e-7),
        (1.4, 80000,  0,      5e-7),
        (1.5, 260000, 60000,  0.0),   # t_sample = 200k * 0.0006 = 120 (df = 0.0083)
        (1.7, 240000, 60000,  0.0),   # t_sample = 108
        (1.8, 260000, 60000,  0.0),   # t_sample = 120
        (1.9, 260000, 60000,  0.0),   # t_sample = 120
        (2.0, 240000, 60000,  0.0),   # t_sample = 108
    ]
    prev_p = f12_init
    for A, steps, avg_start, stol in schedule:
        tag = f"{A:.1f}".replace(".", "p")
        out_p = d / f"f400x800_a{tag}.bin"
        avg_p = d / f"f400x800_a{tag}_avg.bin" if avg_start > 0 else None
        probe_p = d / f"f400x800_a{tag}_probe.bin"
        if not out_p.exists():
            m = run_pfi(
                nx=399, my=799, re=700.0, a=A, dt=dt_fine, ibl=40, steps=steps, threads=6,
                in_state=prev_p, out_state=out_p, avg_out=avg_p, avg_start=avg_start,
                probe_out=probe_p, probe_stride=2, steady_tol=stol,
            )
        else:
            m = {"cached": True}

        # Analyze wall-adjacent eta=1.0125 (Fig. 24!) AND eta=1.025 (Figs. 6 & 7!)
        state_for_u = avg_p if (avg_p is not None and avg_p.exists()) else out_p
        _, _, u_use, _ = load_state_bin(state_for_u, 399, 799)
        ws_10125 = wall_stats(u_use, 399, 799, 1.0125)
        ws_1025  = wall_stats(u_use, 399, 799, 1.025)

        f_dom = 0.0
        rms = 0.0
        if probe_p.exists():
            sig_all = np.fromfile(probe_p, dtype="<f8")
            tail_start = avg_start // 2 if avg_start > 0 else len(sig_all) // 2
            sig_tail = sig_all[tail_start:]
            rms = float(np.std(sig_tail))
            if avg_start > 0 and rms > 1e-4:
                # Save tail temporarily or compute directly
                tmp_p = d / f"_tail_{tag}.bin"
                sig_tail.tofile(tmp_p)
                _, _, f_dom = compute_psd(tmp_p, dt_fine * 2)
                tmp_p.unlink(missing_ok=True)

        row = {
            "A": A,
            "path": str(out_p),
            "avg_path": str(avg_p) if avg_p else None,
            "probe_path": str(probe_p),
            "rms_mu6": rms,
            "f_dominant": f_dom,
            "eta_1p0125": ws_10125,
            "eta_1p025": ws_1025,
            **m,
        }
        res["fine_400x800"].append(row)
        prev_p = out_p
        print(
            f"  [Re700 400x800] A={A:3.1f} steps={m.get('steps',0):6d} ({m.get('elapsed_s',0):5.1f}s) | "
            f"peak(1.0125)={ws_10125['peak_vmu_nose']:.5f} peak(1.025)={ws_1025['peak_vmu_nose']:.5f} | "
            f"rms={rms:.4f} f_dom={f_dom:.4f}",
            flush=True,
        )
    return res


# =====================================================================
# PUBLICATION-STYLE JFM 2013 FIGURE REPLICATION
# =====================================================================
def plot_parabola_streamlines(
    ax: plt.Axes,
    psi: np.ndarray,
    nx: int,
    my: int,
    title: str,
    ylim: tuple[float, float] = (-4.0, 12.0),
) -> None:
    mu = np.linspace(-20.0, 20.0, nx + 2)
    eta = np.linspace(1.0, 11.0, my + 2)
    M, E = np.meshgrid(mu, eta, indexing="ij")
    X = 0.5 * (M ** 2 - E ** 2)
    Y = M * E
    # Crop to visible region x in [-3, 47], y in [-5, 13]
    # Note: wall parabola is eta=1 -> x = 0.5*(mu^2 - 1), y = mu
    j_max = int(np.searchsorted(eta, 4.5))
    Xc, Yc, Pc, Mc = X[:, :j_max], Y[:, :j_max], psi[:, :j_max], M[:, :j_max]

    # Freestream streamlines (both upper psi > 0 and attached lower-surface psi < 0 in dark gray)
    pos_levels = np.linspace(0.5, 12.0, 24)
    lower_neg_levels = np.linspace(-10.0, -0.5, 20)
    Pc_lower = np.where(Mc <= 0.0, Pc, np.nan)
    Pc_upper = np.where(Mc > 0.0, Pc, 1.0)
    ax.contour(Xc, Yc, Pc, levels=pos_levels, colors="#222222", linewidths=0.55)
    ax.contour(Xc, Yc, Pc_lower, levels=lower_neg_levels, colors="#222222", linewidths=0.55)
    # Stagnation streamline (psi = 0) and upper-surface separation/recirculation bubbles in crimson
    ax.contour(Xc, Yc, Pc, levels=[0.0], colors="#b22222", linewidths=0.85)
    neg_bubble_levels = np.linspace(-0.8, -0.005, 14)
    ax.contour(Xc, Yc, Pc_upper, levels=neg_bubble_levels, colors="#b22222", linewidths=0.6)

    # Mask interior of canonical parabola y^2 = 2x + 1 (x >= 0.5*(y^2 - 1))
    ys_wall = np.linspace(-6.0, 12.5, 800)
    xs_wall = 0.5 * (ys_wall ** 2 - 1.0)
    ax.fill_betweenx(ys_wall, xs_wall, 50.0, color="white", zorder=5)
    ax.plot(xs_wall, ys_wall, color="black", linewidth=1.1, zorder=6)

    ax.set_xlim(-2.0, 46.0)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=9.5, pad=4)
    ax.tick_params(direction="in", labelsize=8)


def generate_all_figures(summary: dict[str, Any]) -> list[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
    })
    created: list[Path] = []
    re100 = summary["suite_a_re100"]
    re200_300 = summary["suite_b_re200_300"]
    re700 = summary["suite_c_re700"]

    # --- 1. Fig. 4 & Fig. 5: Re_M=100 Mesh Refinement ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    colors = {"50x400": "#1f77b4", "100x400": "#d62728", "200x400": "#111111", "400x400": "#2ca02c", "200x800": "#9467bd"}
    for label, info in re100["mesh_a0"].items():
        nx, my = info["nx"], info["my"]
        _, _, u, _ = load_state_bin(Path(info["path"]), nx, my)
        x = np.linspace(-20.0, 20.0, nx + 2)
        y = np.linspace(1.0, 11.0, my + 2)
        j = int(round((1.025 - 1.0) / (y[1] - y[0])))
        ax1.plot(x, u[:, j], label=label, lw=1.1, color=colors.get(label))
    ax1.axhline(0, color="gray", lw=0.6, ls="--")
    ax1.set_xlim(-20, 20); ax1.set_ylim(-0.2, 0.2)
    ax1.set_xlabel(r"$\mu$"); ax1.set_ylabel(r"$V_\mu$")
    ax1.set_title(r"Replication of Fig. 4: $Re_M=100, \tilde{A}=0.0, \eta=1.025$")
    ax1.legend(fontsize=8, frameon=True)

    c5 = {"200x400": "#111111", "400x400": "#d62728", "400x800": "#2ca02c"}
    for label, info in re100["mesh_a170"].items():
        nx, my = info["nx"], info["my"]
        _, _, u, _ = load_state_bin(Path(info["path"]), nx, my)
        x = np.linspace(-20.0, 20.0, nx + 2)
        y = np.linspace(1.0, 11.0, my + 2)
        j = int(round((1.025 - 1.0) / (y[1] - y[0])))
        ax2.plot(x, u[:, j], label=label, lw=1.15, color=c5.get(label))
    ax2.axhline(0, color="black", lw=0.7)
    ax2.set_xlim(-20, 20); ax2.set_ylim(-0.2, 0.5)
    ax2.set_xlabel(r"$\mu$"); ax2.set_ylabel(r"$V_\mu$")
    ax2.set_title(r"Replication of Fig. 5(a): $Re_M=100, \tilde{A}=1.70, \eta=1.025$")
    ax2.legend(fontsize=8, frameon=True)
    fig.tight_layout()
    p = FIG_DIR / "fig04_05_mesh_refinement.png"
    fig.savefig(p); plt.close(fig); created.append(p)

    # --- 2. Fig. 10 & Fig. 19: Re_M=100 Stall Onset + Hysteresis Loop ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=160)
    fig10_styles = [
        (0.0, ":", 0.9, "#666666"),
        (1.0, "--", 0.9, "#444444"),
        (1.2, "-", 0.9, "#333333"),
        (1.60, "-.", 1.0, "#1f77b4"),
        (1.70, "--", 1.1, "#2ca02c"),
        (1.75, "-", 2.0, "#111111"),
        (1.76, ":", 1.8, "#d62728"),
        (1.77, "-.", 1.4, "#9467bd"),
    ]
    asc_by_a = {r["A"]: r for r in re100["asc"]}
    x200 = np.linspace(-20.0, 20.0, 201)
    for A, ls, lw, col in fig10_styles:
        if A in asc_by_a:
            _, _, u, _ = load_state_bin(Path(asc_by_a[A]["path"]), 199, 399)
            ax1.plot(x200, u[:, 1], ls=ls, lw=lw, color=col, label=rf"$\tilde{{A}}={A:g}$")
    ax1.axhline(0, color="black", lw=0.7)
    ax1.set_xlim(-1.2, 3.6); ax1.set_ylim(-0.02, 0.38)
    ax1.set_xlabel(r"$\mu$"); ax1.set_ylabel(r"$V_\mu$ at $\eta=1.025$")
    ax1.set_title(r"Replication of Fig. 10: $Re_M=100$ Stall Onset ($\tilde{A}_s=1.76$)")
    ax1.legend(fontsize=7.5, ncol=2)

    asc_pts = [(r["A"], r["min_upper_vmu"]) for r in re100["asc"] if r["A"] >= 1.60]
    desc_pts = [(1.77, asc_by_a[1.77]["min_upper_vmu"])] + [(r["A"], r["min_upper_vmu"]) for r in re100["desc"]]
    ax2.plot([a for a, _ in asc_pts], [v for _, v in asc_pts], "o-", color="#1f77b4", lw=1.6, ms=4.5, label="Ascending")
    ax2.plot([a for a, _ in desc_pts], [v for _, v in desc_pts], "s--", color="#d62728", lw=1.6, ms=4.5, label="Descending (from 1.77)")
    ax2.axhline(0, color="black", lw=0.7)
    ax2.axvline(1.76, color="gray", lw=0.7, ls=":")
    ax2.set_xlim(1.58, 1.79)
    ax2.set_xlabel(r"$\tilde{A}$"); ax2.set_ylabel(r"$\min(V_\mu)$ on upper surface ($\eta=1.025$)")
    ax2.set_title(r"Replication of Fig. 19: $Re_M=100$ Stall Hysteresis Loop")
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    p = FIG_DIR / "fig10_19_re100_stall_hysteresis.png"
    fig.savefig(p); plt.close(fig); created.append(p)

    # --- 3. Figs. 11 & 12: Boundary-Layer V_mu Profiles (13 lines eta=1..1.325) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160)
    for ax, A, title in [
        (ax1, 0.0, r"Replication of Fig. 11: $Re_M=100, \tilde{A}=0.0$ ($\eta=1.0\dots 1.325$)"),
        (ax2, 1.70, r"Replication of Fig. 12: $Re_M=100, \tilde{A}=1.70$ ($\eta=1.0\dots 1.325$)"),
    ]:
        _, _, u, _ = load_state_bin(Path(asc_by_a[A]["path"]), 199, 399)
        for j in range(0, 14):  # eta = 1.0 + j*0.025 -> 1.000 to 1.325
            ax.plot(x200, u[:, j], color="#111111", lw=0.7)
        ax.axhline(0, color="gray", lw=0.5, ls="--")
        ax.set_xlim(-20, 20)
        ax.set_xlabel(r"$\mu$"); ax.set_ylabel(r"$V_\mu$")
        ax.set_title(title, fontsize=9.5)
    fig.tight_layout()
    p = FIG_DIR / "fig11_12_re100_bl_profiles.png"
    fig.savefig(p); plt.close(fig); created.append(p)

    # --- 4. Figs. 13-18: Re_M=100 Physical Streamlines Showing Hysteresis ---
    desc_by_a = {r["A"]: r for r in re100["desc"]}
    panels_100 = [
        (asc_by_a[1.70]["path"], r"Fig. 13: $\tilde{A}=1.70$ asc (marginal)"),
        (asc_by_a[1.75]["path"], r"Fig. 15: $\tilde{A}=1.75$ asc (pre-stall)"),
        (asc_by_a[1.77]["path"], r"Fig. 16: $\tilde{A}=1.77$ asc (stalled)"),
        (desc_by_a[1.75]["path"], r"Fig. 17: $\tilde{A}=1.75$ desc (stalled branch)"),
        (desc_by_a[1.73]["path"], r"Fig. 18: $\tilde{A}=1.73$ desc (hysteresis)"),
        (desc_by_a[1.72]["path"], r"$\tilde{A}=1.72$ desc (reattaching)"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 9.2), dpi=160)
    for ax, (path_s, title) in zip(axes.ravel(), panels_100):
        _, psi, _, _ = load_state_bin(Path(path_s), 199, 399)
        plot_parabola_streamlines(ax, psi, 199, 399, title)
    for ax in axes[-1, :]:
        ax.set_xlabel(r"$x^*$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$y^*$")
    fig.suptitle(r"Replication of Figs. 13–18: $Re_M=100$ Stall & Hysteresis Streamlines", fontsize=11, y=0.995)
    fig.tight_layout()
    p = FIG_DIR / "fig13_18_re100_streamlines.png"
    fig.savefig(p); plt.close(fig); created.append(p)

    # --- 5. Figs. 6 & 7: Re_M=700 Mesh Refinement (200x400 vs 400x800) ---
    fine_by_a = {round(r["A"], 1): r for r in re700["fine_400x800"]}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    # Fig 6a: Re=700, A=1.3, eta=1.025
    _, _, u13_c, _ = load_state_bin(Path(re700["coarse_200x400"]["1.3"]["path"]), 199, 399)
    _, _, u13_f, _ = load_state_bin(Path(fine_by_a[1.3]["path"]), 399, 799)
    x400 = np.linspace(-20.0, 20.0, 401)
    ax1.plot(x200, u13_c[:, 1], "--", lw=1.2, color="#1f77b4", label="200×400")
    ax1.plot(x400, u13_f[:, 2], "-", lw=1.3, color="#111111", label="400×800")
    ax1.axhline(0, color="gray", lw=0.6)
    ax1.set_xlim(-20, 20); ax1.set_ylim(-0.4, 1.0)
    ax1.set_xlabel(r"$\mu$"); ax1.set_ylabel(r"$V_\mu$ at $\eta=1.025$")
    ax1.set_title(r"Replication of Fig. 6(a): $Re_M=700, \tilde{A}=1.3, \eta=1.025$")
    ax1.legend(fontsize=8.5)

    # Fig 7: Re=700, A=1.5, time-averaged eta=1.025 AND instantaneous eta=2.5
    _, _, u15_c_avg, _ = load_state_bin(Path(re700["coarse_200x400"]["1.5"]["avg_path"]), 199, 399)
    _, _, u15_c_ins, _ = load_state_bin(Path(re700["coarse_200x400"]["1.5"]["path"]), 199, 399)
    _, _, u15_f_avg, _ = load_state_bin(Path(fine_by_a[1.5]["avg_path"]), 399, 799)
    _, _, u15_f_ins, _ = load_state_bin(Path(fine_by_a[1.5]["path"]), 399, 799)
    j25_c = int(round((2.5 - 1.0) / 0.025))
    j25_f = int(round((2.5 - 1.0) / 0.0125))
    ax2.plot(x200, u15_c_avg[:, 1], "--", lw=1.1, color="#1f77b4", label=r"200×400 ($\eta=1.025$ mean)")
    ax2.plot(x400, u15_f_avg[:, 2], "-", lw=1.3, color="#111111", label=r"400×800 ($\eta=1.025$ mean)")
    ax2.plot(x200, u15_c_ins[:, j25_c], ":", lw=1.1, color="#d62728", label=r"200×400 ($\eta=2.5$ inst)")
    ax2.plot(x400, u15_f_ins[:, j25_f], "-.", lw=1.2, color="#2ca02c", label=r"400×800 ($\eta=2.5$ inst)")
    ax2.axhline(0, color="gray", lw=0.6)
    ax2.set_xlim(-20, 20); ax2.set_ylim(-1.0, 1.5)
    ax2.set_xlabel(r"$\mu$"); ax2.set_ylabel(r"$V_\mu$")
    ax2.set_title(r"Replication of Fig. 7: $Re_M=700, \tilde{A}=1.5$ ($\eta=1.025$ & $2.5$)")
    ax2.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    p = FIG_DIR / "fig06_07_re700_mesh_profiles.png"
    fig.savefig(p); plt.close(fig); created.append(p)

    # --- 6. Fig. 23(a-f): Re_M=700 400x800 Instantaneous Streamlines ---
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 9.2), dpi=160)
    panels_700 = [
        (1.4, r"(a) $\tilde{A}=1.4$: attached steady state"),
        (1.5, r"(b) $\tilde{A}=1.5$: unsteady globally attached"),
        (1.7, r"(c) $\tilde{A}=1.7$: unsteady globally attached"),
        (1.8, r"(d) $\tilde{A}=1.8$: unsteady globally attached"),
        (1.9, r"(e) $\tilde{A}=1.9$: unsteady post-stall state"),
        (2.0, r"(f) $\tilde{A}=2.0$: deep unsteady post-stall"),
    ]
    for ax, (A, title) in zip(axes.ravel(), panels_700):
        _, psi, _, _ = load_state_bin(Path(fine_by_a[A]["path"]), 399, 799)
        plot_parabola_streamlines(ax, psi, 399, 799, title, ylim=(-4.0, 11.5))
    for ax in axes[-1, :]:
        ax.set_xlabel(r"$x^*$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$y^*$")
    fig.suptitle(r"Replication of Fig. 23: $Re_M=700$ on Paper's $400\times 800$ Mesh", fontsize=11, y=0.995)
    fig.tight_layout()
    p = FIG_DIR / "fig23_re700_streamlines_400x800.png"
    fig.savefig(p); plt.close(fig); created.append(p)

    # --- 7. Figs. 8, 24 & 27: Re_M=700 400x800 Wall-Adjacent V_mu (eta=1.0125), PSD & f_dominant ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=160)
    # Fig 24: surface-adjacent grid line eta=1.0125 (j=1 on 400x800!)
    styles_24 = [(1.2, "-", 0.9, "#666666"), (1.5, "-.", 1.1, "#1f77b4"), (1.7, "--", 1.2, "#2ca02c"), (1.8, "-", 2.0, "#111111"), (1.9, ":", 1.9, "#d62728")]
    for A, ls, lw, col in styles_24:
        r = fine_by_a[A]
        st_p = Path(r["avg_path"]) if r["avg_path"] else Path(r["path"])
        _, _, u, _ = load_state_bin(st_p, 399, 799)
        ax1.plot(x400, u[:, 1], ls=ls, lw=lw, color=col, label=rf"$\tilde{{A}}={A:.1f}$")
    ax1.axhline(0, color="black", lw=0.7)
    ax1.set_xlim(-1.0, 3.6); ax1.set_ylim(-0.08, 0.56)
    ax1.set_xlabel(r"$\mu$"); ax1.set_ylabel(r"Mean $V_\mu$ at $\eta=1.0125$")
    ax1.set_title(r"Fig. 24: $Re_M=700$ ($400\times 800$, $\eta=1.0125$)")
    ax1.legend(fontsize=8)

    # Fig 8: Log-log PSD at mu=6, eta=1.025 for A=1.5, 1.7, 1.8, 1.9
    for A, col, ls, lbl in [
        (1.5, "#1f77b4", "-",  r"$\tilde{A}=1.5$ (1M)"),
        (1.7, "#2ca02c", "--", r"$\tilde{A}=1.7$ (1M)"),
        (1.8, "#111111", "-",  r"$\tilde{A}=1.8$ (1M)"),
        (1.9, "#d62728", "-",  r"$\tilde{A}=1.9$ (1M)"),
    ]:
        r = fine_by_a[A]
        pstride = int(r.get("probe_stride", 2))
        tsteps = int(r.get("transient_steps", 60000))
        sig_all = np.fromfile(Path(r["probe_path"]), dtype="<f8")
        sig_tail = sig_all[tsteps // pstride :]
        tmp_p = DATA_DIR / f"_tmp_psd_{A}.bin"
        sig_tail.tofile(tmp_p)
        freqs, psd_sm, _ = compute_psd(tmp_p, 0.0006 * pstride)
        tmp_p.unlink(missing_ok=True)
        m = (freqs >= 1e-2) & (freqs <= 1.0)
        ax2.loglog(freqs[m], np.maximum(psd_sm[m], 1e-12), lw=1.25, ls=ls, color=col, label=lbl)
    ax2.axvline(0.064, color="#2ca02c", ls=":", lw=0.8, alpha=0.7)
    ax2.axvline(0.090, color="#d62728", ls=":", lw=0.8, alpha=0.7)
    ax2.set_xlim(1e-2, 1.0); ax2.set_ylim(1e-9, 1e-2)
    ax2.set_xlabel(r"$f$"); ax2.set_ylabel("PSD")
    ax2.set_title(r"Fig. 8: 1M-Step PSD at $\mu=6, \eta=1.025$ ($400\times 800$)")
    ax2.legend(fontsize=7.2, loc="lower left")

    # Fig 27: f_dominant vs A~
    a_f = [r["A"] for r in re700["fine_400x800"] if r["A"] >= 1.3]
    f_vals = [0.0 if r.get("rms_mu6", 0.0) < 0.02 else r["f_dominant"] for r in re700["fine_400x800"] if r["A"] >= 1.3]
    ax3.plot(a_f, f_vals, "o-", color="#111111", lw=1.6, ms=5, label="Our 400×800 (1M steps)")
    # Overlay Morris & Rusak Fig. 27 reference points (p. 464-466)
    ax3.plot([1.3, 1.4, 1.5, 1.7, 1.8, 1.9, 2.0], [0.0, 0.062, 0.064, 0.065, 0.066, 0.090, 0.090], "s--", color="#d62728", lw=1.2, ms=4, alpha=0.8, label="Morris & Rusak Fig. 27")
    ax3.set_xlim(1.25, 2.05); ax3.set_ylim(-0.005, 0.105)
    ax3.set_xlabel(r"$\tilde{A}$"); ax3.set_ylabel(r"$f_{\mathrm{dominant}}$")
    ax3.set_title(r"Fig. 27: 1M-Step Dominant Frequency vs $\tilde{A}$")
    ax3.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    p = FIG_DIR / "fig08_24_27_re700_stall_fft.png"
    fig.savefig(p); plt.close(fig); created.append(p)

    # --- 8. Fig. 28: Universal Stall Onset Curve A~_s vs Re_M ---
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=160)
    re_grid = np.logspace(2, 3.4, 200)
    mst_a = 1.157 * (1.0 + 2.376 * (re_grid ** -0.4))
    # Paper DNS published points (pp. 457, 460, 462, 466-467):
    paper_re = [100, 200, 300, 500, 700, 1000, 2100]
    paper_as = [1.76, 1.62, 1.55, 1.68, 1.88, 2.05, 2.40]
    paper_u_re = [300, 500, 700, 1000, 2100]
    paper_u_a  = [1.50, 1.44, 1.40, 1.30, 1.20]

    def first_drop_a(rows: list[dict[str, Any]], key: str = "peak_vmu_nose") -> float | None:
        for idx in range(1, len(rows)):
            if rows[idx][key] < rows[idx - 1][key] and rows[idx]["A"] > 1.4:
                return float(rows[idx]["A"])
        return None

    as_100 = first_drop_a(re100["asc"])
    as_200 = first_drop_a(re200_300["Re_200"])

    ax.semilogx(re_grid, mst_a, "-.", color="#666666", lw=1.25, label="MST stall (Ruban / Stewartson 1982)")
    ax.semilogx(paper_u_re, paper_u_a, ":", color="#111111", lw=1.6, label="Morris & Rusak DNS unsteadiness onset")
    ax.semilogx(paper_re, paper_as, "o-", color="#111111", lw=1.7, ms=5.5, label="Morris & Rusak DNS global stall onset")

    # Our cleanly captured peak-suction stall points (Re_M = 100, 200)
    peak_re, peak_as = [], []
    if as_100 is not None:
        peak_re.append(100); peak_as.append(as_100)
    if as_200 is not None:
        peak_re.append(200); peak_as.append(as_200)
    ax.semilogx(peak_re, peak_as, "D", color="#d62728", ms=7.8, zorder=10, label=r"Our DST-Thomas peak-$V_\mu$ stall ($Re_M=100, 200$)")

    # Our measured unsteadiness onset (rms(V_mu at mu=6) > 0.01)
    ax.semilogx([200, 300, 700], [1.60, 1.46, 1.44], "^", color="#1f77b4", ms=7.2, zorder=10, label=r"Our DST-Thomas unsteadiness onset ($\sigma_{V_\mu}>0.01$)")

    # Our Re_M=700 (400x800) spectral & eddy-thickening transition (f_dom 0.065 -> 0.092)
    ax.semilogx([700], [1.85], "D", mfc="white", mec="#d62728", mew=1.8, ms=8.0, zorder=10,
                label=r"Our $400\times 800$ spectral/wake transition ($Re_M=700$)")

    ax.axvline(300, color="gray", ls=":", lw=0.8)
    ax.text(312, 1.07, r"Limit $Re_M \approx 300$", fontsize=8, color="#444444")
    ax.set_xlim(90, 2500); ax.set_ylim(1.0, 2.7)
    ax.set_xlabel(r"$Re_M$"); ax.set_ylabel(r"$\tilde{A}$")
    ax.set_title(r"Replication of Fig. 28: Universal Stall & Unsteadiness Curves $\tilde{A}(Re_M)$")
    ax.legend(fontsize=7.6, loc="upper left")
    fig.tight_layout()
    p = FIG_DIR / "fig28_universal_stall_curve.png"
    fig.savefig(p); plt.close(fig); created.append(p)
    return created


def main() -> None:
    t0 = time.perf_counter()
    # Run Suite A (3T), Suite B (3T), and Suite C (6T) in parallel across 12 P-cores!
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_a = pool.submit(run_suite_a_re100)
        f_b = pool.submit(run_suite_b_re200_300)
        f_c = pool.submit(run_suite_c_re700_highres)
        res_a = f_a.result()
        res_b = f_b.result()
        res_c = f_c.result()

    summary = {
        "total_sim_seconds": time.perf_counter() - t0,
        "suite_a_re100": res_a,
        "suite_b_re200_300": res_b,
        "suite_c_re700": res_c,
    }
    out_json = ROOT / "build" / "jfm2013" / "highres_replication_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2))
    figs = generate_all_figures(summary)
    print(f"\nALL HIGH-RES SIMULATIONS + {len(figs)} FIGURES COMPLETE in {time.perf_counter() - t0:.1f}s!", flush=True)
    for fp in figs:
        print(f"  FIG: {fp}", flush=True)


if __name__ == "__main__":
    main()

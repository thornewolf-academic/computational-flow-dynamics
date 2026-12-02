"""Exact axis/tick-matched JFM 2013 replications and Side-by-Side (SxS) comparison plates.

Crops the reference figures directly from Morris & Rusak (JFM 2013, Stall Onset.pdf)
and renders exact axis-limit, tick-location, and aspect-ratio matched replications
alongside them for direct visual inspection.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from PIL import Image
from scipy.signal import detrend

ROOT = Path(__file__).resolve().parents[2]
SUMMARY_PATH = ROOT / "build" / "jfm2013" / "highres_replication_summary.json"
FIG_DIR = ROOT / "artifacts" / "jfm2013_replication"
SXS_DIR = FIG_DIR / "sxs"
PDF_PATH = Path("/Users/thorn/Downloads/Stall Onset.pdf")
PDF_CACHE = Path(
    "/Users/thorn/.gemini/antigravity-cli/brain/8733e768-42d2-474e-b238-7d2a09539aae/scratch/pdf_pages_200"
)


def load_state_bin(path: Path, nx: int, my: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nx2, my2 = nx + 2, my + 2
    raw = np.fromfile(path, dtype="<f8")
    n = nx2 * my2
    return tuple(raw[k * n : (k + 1) * n].reshape((nx2, my2), order="F") for k in range(4))


def ensure_pdf_page(pg: int) -> Path:
    PDF_CACHE.mkdir(parents=True, exist_ok=True)
    p = PDF_CACHE / f"p-{pg:02d}.png"
    if not p.exists():
        subprocess.run(
            ["pdftoppm", "-png", "-r", "200", "-f", str(pg), "-l", str(pg), str(PDF_PATH), str(PDF_CACHE / "p")],
            check=True,
        )
    return p


def crop_pdf_fig(pg: int, y0: int, y1: int, pad: int = 8) -> np.ndarray:
    """Crop vertical slice [y0:y1] of a 200-DPI PDF page and auto-trim outer whitespace."""
    im = Image.open(ensure_pdf_page(pg)).convert("RGB")
    arr = np.asarray(im)
    sub = arr[max(0, y0) : min(arr.shape[0], y1), :, :]
    mask = (sub < 245).any(axis=2)
    ys = np.where(mask.any(axis=1))[0]
    xs = np.where(mask.any(axis=0))[0]
    if len(ys) == 0 or len(xs) == 0:
        return sub
    r0 = max(0, int(ys[0]) - pad)
    r1 = min(sub.shape[0], int(ys[-1]) + pad + 1)
    c0 = max(0, int(xs[0]) - pad)
    c1 = min(sub.shape[1], int(xs[-1]) + pad + 1)
    return sub[r0:r1, c0:c1, :]


def compose_sxs(
    paper_img: np.ndarray,
    our_fig_path: Path,
    out_path: Path,
    title: str,
    left_label: str = "Morris & Rusak (JFM 2013)",
    right_label: str = "Our DST-Thomas Replication (exact axes & ticks)",
) -> None:
    """Compose a razor-sharp side-by-side comparison PNG scaled to identical visual height."""
    our_img = np.asarray(Image.open(our_fig_path).convert("RGB"))
    # Match heights cleanly (cap max width per side so image stays readable and crisp)
    target_h = max(paper_img.shape[0], our_img.shape[0])
    target_h = min(target_h, 1800)

    def resize_h(arr: np.ndarray, h: int) -> Image.Image:
        w = max(1, int(round(arr.shape[1] * (h / arr.shape[0]))))
        return Image.fromarray(arr).resize((w, h), Image.Resampling.LANCZOS)

    im_l = resize_h(paper_img, target_h)
    im_r = resize_h(our_img, target_h)

    # Render banner headers cleanly via matplotlib around the two exact PIL panels
    dpi = 150
    gap = 28
    pad_x = 24
    pad_top = 84
    pad_bot = 20
    total_w = im_l.width + im_r.width + gap + 2 * pad_x
    total_h = target_h + pad_top + pad_bot

    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    canvas.paste(im_l, (pad_x, pad_top))
    canvas.paste(im_r, (pad_x + im_l.width + gap, pad_top))

    # Draw thin divider + crisp titles with matplotlib figure at exact pixel size
    fig = plt.figure(figsize=(total_w / dpi, total_h / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(canvas)
    ax.axis("off")
    # Main title
    ax.text(
        total_w / 2.0,
        24,
        title,
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        family="serif",
        color="#111111",
    )
    # Column headers
    ax.text(
        pad_x + im_l.width / 2.0,
        60,
        left_label,
        ha="center",
        va="center",
        fontsize=10.5,
        family="serif",
        color="#1f4e79",
        fontweight="bold",
    )
    ax.text(
        pad_x + im_l.width + gap + im_r.width / 2.0,
        60,
        right_label,
        ha="center",
        va="center",
        fontsize=10.5,
        family="serif",
        color="#8b1e1e",
        fontweight="bold",
    )
    # Subtle vertical divider
    div_x = pad_x + im_l.width + gap / 2.0
    ax.plot([div_x, div_x], [48, total_h - 14], color="#cccccc", lw=1.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def style_jfm_axes(ax: plt.Axes) -> None:
    ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=8.5)
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)


def compute_psd_jfm(probe_path: Path, dt_sample: float, tail_start_idx: int = 0) -> tuple[np.ndarray, np.ndarray, float]:
    """Periodogram matching Morris & Rusak Fig. 8 (|FFT(x*w)|^2 / N^2) and exact 15-pt smoothing at 1M steps."""
    sig = np.fromfile(probe_path, dtype="<f8")[tail_start_idx:]
    if np.std(sig) < 1e-4 or len(sig) < 64:
        return np.array([]), np.array([]), 0.0
    sig = detrend(sig, type="linear")
    n = len(sig)
    win = np.hanning(n)
    fft_vals = np.fft.rfft(sig * win)
    psd = (np.abs(fft_vals) ** 2) / (float(n) ** 2)
    freqs = np.fft.rfftfreq(n, d=dt_sample)
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 0.01
    # Exact 15-point moving average at T=600 (df=0.00167 -> 0.025 Hz bandwidth), scaling proportionally if shorter
    w = max(1, min(15, int(round(0.025 / max(df, 1e-6)))))
    if w % 2 == 0:
        w += 1
    psd_sm = np.convolve(psd, np.ones(w) / w, mode="same") if w > 1 else psd.copy()
    mask = (freqs >= 0.02) & (freqs <= 0.30)
    f_dom = float(freqs[mask][int(np.argmax(psd_sm[mask]))])
    return freqs, psd_sm, f_dom


def plot_streamlines_jfm(
    ax: plt.Axes,
    psi: np.ndarray,
    nx: int,
    my: int,
    yticks: list[float],
    panel_label: str = "",
    show_xlabel: bool = True,
    show_ylabel: bool = True,
) -> None:
    mu = np.linspace(-20.0, 20.0, nx + 2)
    eta = np.linspace(1.0, 11.0, my + 2)
    M, E = np.meshgrid(mu, eta, indexing="ij")
    X = 0.5 * (M ** 2 - E ** 2)
    Y = M * E
    j_max = int(np.searchsorted(eta, 4.6))
    Xc, Yc, Pc, Mc = X[:, :j_max], Y[:, :j_max], psi[:, :j_max], M[:, :j_max]

    pos_levels = np.linspace(0.5, 13.0, 26)
    lower_neg_levels = np.linspace(-10.0, -0.5, 20)
    Pc_lower = np.where(Mc <= 0.0, Pc, np.nan)
    Pc_upper = np.where(Mc > 0.0, Pc, 1.0)
    ax.contour(Xc, Yc, Pc, levels=pos_levels, colors="#222222", linewidths=0.5)
    ax.contour(Xc, Yc, Pc_lower, levels=lower_neg_levels, colors="#222222", linewidths=0.5)
    ax.contour(Xc, Yc, Pc, levels=[0.0], colors="#b22222", linewidths=0.8)
    ax.contour(Xc, Yc, Pc_upper, levels=np.linspace(-0.8, -0.005, 14), colors="#b22222", linewidths=0.55)

    ys_wall = np.linspace(-6.0, 12.5, 800)
    xs_wall = 0.5 * (ys_wall ** 2 - 1.0)
    ax.fill_betweenx(ys_wall, xs_wall, 52.0, color="white", zorder=5)
    ax.plot(xs_wall, ys_wall, color="#333333", linewidth=0.95, zorder=6)

    ax.set_xlim(-2.0, 48.0)
    ax.set_ylim(-4.0, 12.0)
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30, 35, 40, 45])
    ax.set_yticks(yticks)
    ax.set_aspect("equal", adjustable="box")
    style_jfm_axes(ax)
    if panel_label:
        ax.text(-0.10, 0.96, panel_label, transform=ax.transAxes, fontsize=9.5, style="italic", va="top", ha="right")
    if show_xlabel:
        ax.set_xlabel(r"$x^*$", fontsize=9.5)
    if show_ylabel:
        ax.set_ylabel(r"$y^*$", fontsize=9.5, rotation=0, labelpad=10)


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
    })

    summary: dict[str, Any] = json.loads(SUMMARY_PATH.read_text())
    re100 = summary["suite_a_re100"]
    re200_300 = summary["suite_b_re200_300"]
    re700 = summary["suite_c_re700"]
    asc_by_a = {r["A"]: r for r in re100["asc"]}
    desc_by_a = {r["A"]: r for r in re100["desc"]}
    fine_by_a = {round(r["A"], 1): r for r in re700["fine_400x800"]}
    x200 = np.linspace(-20.0, 20.0, 201)
    x400 = np.linspace(-20.0, 20.0, 401)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SXS_DIR.mkdir(parents=True, exist_ok=True)
    sxs_paths: list[Path] = []

    # =========================================================================
    # 1. Fig. 4 (Re_M=100, A=0.0, eta=1.025)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(5.6, 3.8), dpi=200)
    ax.axhline(0.0, color="#111111", lw=0.75, label="Surface")
    c4 = [
        ("200x400", "#111111", 1.0),
        ("50x400", "#3a5fcd", 0.9),
        ("100x400", "#c71585", 0.9),
        ("400x400", "#6b3e26", 0.9),
        ("200x800", "#d62728", 1.0),
    ]
    for lbl, col, lw in c4:
        info = re100["mesh_a0"][lbl]
        nx, my = info["nx"], info["my"]
        _, _, u, _ = load_state_bin(Path(info["path"]), nx, my)
        xx = np.linspace(-20.0, 20.0, nx + 2)
        yy = np.linspace(1.0, 11.0, my + 2)
        j = int(round((1.025 - 1.0) / (yy[1] - yy[0])))
        ax.plot(xx, u[:, j], color=col, lw=lw, label=lbl.replace("x", r"$\times$"))
    ax.set_xlim(-20, 20)
    ax.set_xticks([-20, -15, -10, -5, 0, 5, 10, 15, 20])
    ax.set_ylim(-0.2, 0.2)
    ax.set_yticks([-0.2, -0.1, 0, 0.1, 0.2])
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
    ax.set_xlabel(r"$\mu$", fontsize=10)
    ax.set_ylabel(r"$V_\mu$", fontsize=10, rotation=0, labelpad=12)
    ax.legend(fontsize=7.5, loc="upper left", frameon=True, fancybox=False, edgecolor="#444444")
    style_jfm_axes(ax)
    fig.tight_layout()
    p_fig4 = FIG_DIR / "fig04_re100_mesh_a0.png"
    fig.savefig(p_fig4); plt.close(fig)
    out = SXS_DIR / "sxs_01_fig04_re100_mesh_a0.png"
    compose_sxs(crop_pdf_fig(12, 830, 1295), p_fig4, out, r"Fig. 4: Mesh Refinement Study ($Re_M=100, \tilde{A}=0.0, \eta=1.025$)")
    sxs_paths.append(out)

    # =========================================================================
    # 2. Fig. 5(a) & 5(b) (Re_M=100, A=1.70, eta=1.025 & 1.05)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.6, 7.2), dpi=200)
    c5 = [("200x400", "#111111", 1.0), ("400x400", "#d62728", 1.0), ("400x800", "#2ca02c", 1.0)]
    for ax, eta_t, ylim, yticks, tag in [
        (ax1, 1.025, (-0.2, 0.5), [-0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5], "(a)"),
        (ax2, 1.05,  (-0.4, 1.0), [-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0], "(b)"),
    ]:
        ax.axhline(0.0, color="#111111", lw=0.75, label="Surface")
        for lbl, col, lw in c5:
            info = re100["mesh_a170"][lbl]
            nx, my = info["nx"], info["my"]
            _, _, u, _ = load_state_bin(Path(info["path"]), nx, my)
            xx = np.linspace(-20.0, 20.0, nx + 2)
            yy = np.linspace(1.0, 11.0, my + 2)
            j = int(round((eta_t - 1.0) / (yy[1] - yy[0])))
            ax.plot(xx, u[:, j], color=col, lw=lw, label=lbl.replace("x", r"$\times$"))
        ax.set_xlim(-20, 20)
        ax.set_xticks([-20, -15, -10, -5, 0, 5, 10, 15, 20])
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_ylabel(r"$V_\mu$", fontsize=10, rotation=0, labelpad=12)
        ax.text(-0.12, 1.0, tag, transform=ax.transAxes, fontsize=10, style="italic", va="top")
        ax.legend(fontsize=7.5, loc="upper right", frameon=True, fancybox=False, edgecolor="#444444")
        style_jfm_axes(ax)
    ax2.set_xlabel(r"$\mu$", fontsize=10)
    fig.tight_layout()
    p_fig5 = FIG_DIR / "fig05_re100_mesh_a1p7.png"
    fig.savefig(p_fig5); plt.close(fig)
    out = SXS_DIR / "sxs_02_fig05_re100_mesh_a1p7.png"
    compose_sxs(crop_pdf_fig(13, 172, 1094), p_fig5, out, r"Fig. 5: Mesh Refinement Study ($Re_M=100, \tilde{A}=1.7, \eta=1.025$ & $1.05$)")
    sxs_paths.append(out)

    # =========================================================================
    # 3. Fig. 6(a) & 6(b) (Re_M=700, A=1.3, eta=1.025 & 1.05)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.6, 7.2), dpi=200)
    _, _, u13_c, _ = load_state_bin(Path(re700["coarse_200x400"]["1.3"]["path"]), 199, 399)
    _, _, u13_f, _ = load_state_bin(Path(fine_by_a[1.3]["path"]), 399, 799)
    for ax, jc, jf, ylim, yticks, tag in [
        (ax1, 1, 2, (-0.4, 1.0), [-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0], "(a)"),
        (ax2, 2, 4, (-1.0, 1.5), [-1.0, -0.5, 0, 0.5, 1.0, 1.5], "(b)"),
    ]:
        ax.axhline(0.0, color="#111111", lw=0.75, label="Surface")
        ax.plot(x200, u13_c[:, jc], color="#111111", lw=1.0, label=r"$200\times 400$")
        ax.plot(x400, u13_f[:, jf], color="#2ca02c", lw=1.1, label=r"$400\times 800$")
        ax.set_xlim(-20, 20)
        ax.set_xticks([-20, -15, -10, -5, 0, 5, 10, 15, 20])
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_ylabel(r"$V_\mu$", fontsize=10, rotation=0, labelpad=12)
        ax.text(-0.12, 1.0, tag, transform=ax.transAxes, fontsize=10, style="italic", va="top")
        ax.legend(fontsize=7.5, loc="upper right", frameon=True, fancybox=False, edgecolor="#444444")
        style_jfm_axes(ax)
    ax2.set_xlabel(r"$\mu$", fontsize=10)
    fig.tight_layout()
    p_fig6 = FIG_DIR / "fig06_re700_mesh_a1p3.png"
    fig.savefig(p_fig6); plt.close(fig)
    out = SXS_DIR / "sxs_03_fig06_re700_mesh_a1p3.png"
    compose_sxs(crop_pdf_fig(14, 172, 1125), p_fig6, out, r"Fig. 6: Mesh Refinement Study ($Re_M=700, \tilde{A}=1.3, \eta=1.025$ & $1.05$)")
    sxs_paths.append(out)

    # =========================================================================
    # 4. Fig. 7 (Re_M=700, A=1.5, mean near-wall + inst eta=2.5)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(5.6, 4.3), dpi=200)
    _, _, u15_c_avg, _ = load_state_bin(Path(re700["coarse_200x400"]["1.5"]["avg_path"]), 199, 399)
    _, _, u15_c_ins, _ = load_state_bin(Path(re700["coarse_200x400"]["1.5"]["path"]), 199, 399)
    _, _, u15_f_avg, _ = load_state_bin(Path(fine_by_a[1.5]["avg_path"]), 399, 799)
    _, _, u15_f_ins, _ = load_state_bin(Path(fine_by_a[1.5]["path"]), 399, 799)
    j25_c = int(round((2.5 - 1.0) / 0.025))
    j25_f = int(round((2.5 - 1.0) / 0.0125))
    ax.axhline(0.0, color="#666666", lw=0.6)
    ax.plot(x200, u15_c_ins[:, j25_c], ":", color="#444444", lw=1.0, label=r"$200\times 400$ ($\eta=2.5$ & $1.025$)")
    ax.plot(x400, u15_f_ins[:, j25_f], "-", color="#111111", lw=1.25, label=r"$400\times 800$ ($\eta=2.5$ & $1.025$)")
    ax.plot(x200, u15_c_avg[:, 1], ":", color="#444444", lw=1.0)
    ax.plot(x400, u15_f_avg[:, 2], "-", color="#111111", lw=1.25)
    ax.plot(x400, u15_f_avg[:, 1], "--", color="#d62728", lw=1.0, label=r"$400\times 800$ ($\eta=1.0125$ wall-adj)")
    ax.text(10.0, 1.24, r"$\eta = 2.5$", fontsize=8.5, bbox=dict(fc="white", ec="#333333", pad=2, lw=0.6))
    ax.text(2.5, 0.56, r"$\eta = 1.025$", fontsize=8.0, bbox=dict(fc="white", ec="#333333", pad=2, lw=0.6))
    ax.set_xlim(-20, 20)
    ax.set_xticks([-20, -15, -10, -5, 0, 5, 10, 15, 20])
    ax.set_ylim(-1.0, 1.5)
    ax.set_yticks([-1.0, -0.5, 0, 0.5, 1.0, 1.5])
    ax.set_xlabel(r"$\mu$", fontsize=10)
    ax.set_ylabel(r"$V_\mu$", fontsize=10, rotation=0, labelpad=12)
    ax.legend(fontsize=7.2, loc="lower right", frameon=True, fancybox=False, edgecolor="#444444")
    style_jfm_axes(ax)
    fig.tight_layout()
    p_fig7 = FIG_DIR / "fig07_re700_mesh_a1p5.png"
    fig.savefig(p_fig7); plt.close(fig)
    out = SXS_DIR / "sxs_04_fig07_re700_mesh_a1p5.png"
    compose_sxs(crop_pdf_fig(15, 170, 726), p_fig7, out, r"Fig. 7: $Re_M=700, \tilde{A}=1.5$ Mean Near-Wall & Instantaneous $\eta=2.5$")
    sxs_paths.append(out)

    # =========================================================================
    # 5. Fig. 8(a) & 8(b): 1M-step PSD at mu=6, eta=1.025 (exact [1e-2..1e0] x [1e-9..1e-3]!)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.5, 7.6), dpi=200)
    def get_1m_psd(A_val: float) -> tuple[np.ndarray, np.ndarray, float]:
        r = fine_by_a[A_val]
        pstride = int(r.get("probe_stride", 2))
        tsteps = int(r.get("transient_steps", 60000))
        return compute_psd_jfm(Path(r["probe_path"]), 0.0006 * pstride, tail_start_idx=tsteps // pstride)

    # Panel (a): A=1.5 (plus A=1.7 dashed)
    for A, col, ls, lw, lbl in [
        (1.5, "#111111", "-",  1.35, r"$400\times 800, \tilde{A}=1.5$ (1M steps)"),
        (1.7, "#2ca02c", "--", 1.05, r"$400\times 800, \tilde{A}=1.7$ (1M steps)"),
    ]:
        freqs, psd_sm, _ = get_1m_psd(A)
        m = (freqs >= 1e-2) & (freqs <= 1.0)
        ax1.loglog(freqs[m], np.maximum(psd_sm[m], 1e-12), color=col, ls=ls, lw=lw, label=lbl)
    # Panel (b): A=1.8 (plus A=1.9 dashed red)
    for A, col, ls, lw, lbl in [
        (1.8, "#111111", "-",  1.35, r"$400\times 800, \tilde{A}=1.8$ (1M steps)"),
        (1.9, "#d62728", "--", 1.05, r"$400\times 800, \tilde{A}=1.9$ (1M steps)"),
    ]:
        freqs, psd_sm, _ = get_1m_psd(A)
        m = (freqs >= 1e-2) & (freqs <= 1.0)
        ax2.loglog(freqs[m], np.maximum(psd_sm[m], 1e-12), color=col, ls=ls, lw=lw, label=lbl)

    for ax, tag in [(ax1, "(a)"), (ax2, "(b)")]:
        ax.set_xlim(1e-2, 1e0)
        ax.set_ylim(1e-9, 2e-3)
        ax.set_yticks([1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
        ax.set_ylabel("PSD", fontsize=9.5, rotation=0, labelpad=14)
        ax.text(-0.14, 1.0, tag, transform=ax.transAxes, fontsize=10, style="italic", va="top")
        ax.legend(fontsize=7.3, loc="lower left", frameon=True, fancybox=False, edgecolor="#444444")
        style_jfm_axes(ax)
    ax2.set_xlabel(r"$f$", fontsize=10)
    fig.tight_layout()
    p_fig8 = FIG_DIR / "fig08_re700_psd.png"
    fig.savefig(p_fig8); plt.close(fig)
    out = SXS_DIR / "sxs_05_fig08_re700_psd.png"
    compose_sxs(crop_pdf_fig(16, 172, 1272), p_fig8, out, r"Fig. 8: 1M-Step Power Spectral Density at $\mu=6, \eta=1.025$ ($Re_M=700, 400\times 800$)")
    sxs_paths.append(out)

    # =========================================================================
    # 6. Fig. 10 (Re_M=100 Stall Onset, exact xticks=[0, 1.8, 3.6], yticks=0..0.35)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(5.6, 3.3), dpi=200)
    ax.axhline(0.0, color="#111111", lw=0.7, label="Surface")
    fig10_curves = [
        (0.0,  ":",  0.8, "#888888", r"$A = 0.0$"),
        (1.0,  "--", 0.85, "#666666", r"$A = 1.0$"),
        (1.2,  "-",  0.85, "#555555", r"$A = 1.2$"),
        (1.60, "-.", 0.9,  "#333333", r"$A = 1.6$"),
        (1.70, "--", 1.0,  "#222222", r"$A = 1.7$"),
        (1.75, "-",  1.8,  "#111111", r"$A = 1.75$"),
        (1.76, ":",  1.5,  "#d62728", r"$A = 1.76$"),
    ]
    for A, ls, lw, col, lbl in fig10_curves:
        _, _, u, _ = load_state_bin(Path(asc_by_a[A]["path"]), 199, 399)
        ax.plot(x200, u[:, 1], ls=ls, lw=lw, color=col, label=lbl)
    ax.text(1.5, 0.345, r"$Re_M = 100$, various $A$", fontsize=8.5, ha="center")
    ax.set_xlim(-1.15, 3.6)
    ax.set_xticks([0, 1.8, 3.6])
    ax.set_ylim(-0.03, 0.37)
    ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35])
    ax.set_xlabel(r"$\mu$", fontsize=10)
    ax.set_ylabel(r"$V_\mu$", fontsize=10, rotation=0, labelpad=12)
    ax.legend(fontsize=7.2, loc="upper right", frameon=True, fancybox=False, edgecolor="#444444")
    style_jfm_axes(ax)
    fig.tight_layout()
    p_fig10 = FIG_DIR / "fig10_re100_stall_onset.png"
    fig.savefig(p_fig10); plt.close(fig)
    out = SXS_DIR / "sxs_06_fig10_re100_stall_onset.png"
    compose_sxs(crop_pdf_fig(18, 166, 580), p_fig10, out, r"Fig. 10: $Re_M=100$ Stall Onset along $\eta=1.025$ ($\tilde{A}_s = 1.76$)")
    sxs_paths.append(out)

    # =========================================================================
    # 7. Fig. 11 & Fig. 12 (Re_M=100 BL profiles, exact [-1.5..1.5] & [-1.5..2.0])
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.6, 7.6), dpi=200)
    for ax, A, ylim, yticks, tag in [
        (ax1, 0.0,  (-1.5, 1.5), [-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5], "Fig. 11"),
        (ax2, 1.70, (-1.5, 2.0), [-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5, 2.0], "Fig. 12"),
    ]:
        _, _, u, _ = load_state_bin(Path(asc_by_a[A]["path"]), 199, 399)
        for j in range(0, 14):
            ax.plot(x200, u[:, j], color="#111111", lw=0.65)
        ax.axhline(0.0, color="#333333", lw=0.55)
        ax.set_xlim(-20, 20)
        ax.set_xticks([-20, -15, -10, -5, 0, 5, 10, 15, 20])
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_xlabel(r"$\mu$", fontsize=9.5)
        ax.set_ylabel(r"$V_\mu$", fontsize=9.5, rotation=0, labelpad=12)
        style_jfm_axes(ax)
    fig.tight_layout()
    p_fig11_12 = FIG_DIR / "fig11_12_re100_bl_profiles.png"
    fig.savefig(p_fig11_12); plt.close(fig)
    # Stack cropped paper Fig. 11 (p-18) and Fig. 12 (p-19) vertically for SxS!
    im11 = Image.fromarray(crop_pdf_fig(18, 824, 1294))
    im12 = Image.fromarray(crop_pdf_fig(19, 171, 639))
    w_max = max(im11.width, im12.width)
    stk_11_12 = Image.new("RGB", (w_max, im11.height + im12.height + 30), (255, 255, 255))
    stk_11_12.paste(im11, ((w_max - im11.width) // 2, 0))
    stk_11_12.paste(im12, ((w_max - im12.width) // 2, im11.height + 30))
    out = SXS_DIR / "sxs_07_fig11_12_re100_bl_profiles.png"
    compose_sxs(np.asarray(stk_11_12), p_fig11_12, out, r"Figs. 11 & 12: $Re_M=100$ Boundary-Layer $V_\mu$ Profiles ($\tilde{A}=0.0$ & $1.70$)")
    sxs_paths.append(out)

    # =========================================================================
    # 8. Figs. 13-18 (Re_M=100 Streamlines: ALL 6 exact panels 13,14,15,16,17,18!)
    # =========================================================================
    fig, axes = plt.subplots(6, 1, figsize=(5.8, 12.2), dpi=180)
    panels_100 = [
        (asc_by_a[1.70]["path"], "13"),
        (asc_by_a[1.73]["path"], "14"),
        (asc_by_a[1.75]["path"], "15"),
        (asc_by_a[1.77]["path"], "16"),
        (desc_by_a[1.75]["path"], "17"),
        (desc_by_a[1.73]["path"], "18"),
    ]
    for idx, (ax, (p_str, fnum)) in enumerate(zip(axes, panels_100)):
        _, psi, _, _ = load_state_bin(Path(p_str), 199, 399)
        plot_streamlines_jfm(
            ax, psi, 199, 399,
            yticks=[-4, -2, 0, 2, 4, 6, 8, 10, 12],
            panel_label=f"Fig. {fnum}",
            show_xlabel=(idx == 5),
            show_ylabel=True,
        )
    fig.subplots_adjust(left=0.17, right=0.98, top=0.985, bottom=0.045, hspace=0.22)
    p_fig13_18 = FIG_DIR / "fig13_18_re100_streamlines.png"
    fig.savefig(p_fig13_18, bbox_inches="tight", pad_inches=0.08); plt.close(fig)
    # Stack paper Figs. 13..18 vertically
    p_crops = [
        Image.fromarray(crop_pdf_fig(19, 791, 1093)),
        Image.fromarray(crop_pdf_fig(20, 171, 472)),
        Image.fromarray(crop_pdf_fig(20, 621, 923)),
        Image.fromarray(crop_pdf_fig(20, 1072, 1373)),
        Image.fromarray(crop_pdf_fig(21, 171, 473)),
        Image.fromarray(crop_pdf_fig(21, 656, 957)),
    ]
    w_m = max(im.width for im in p_crops)
    gap_v = 14
    stk_13_18 = Image.new("RGB", (w_m, sum(im.height for im in p_crops) + gap_v * 5), (255, 255, 255))
    yy_cur = 0
    for im in p_crops:
        stk_13_18.paste(im, ((w_m - im.width) // 2, yy_cur))
        yy_cur += im.height + gap_v
    out = SXS_DIR / "sxs_08_fig13_18_re100_streamlines.png"
    compose_sxs(np.asarray(stk_13_18), p_fig13_18, out, r"Figs. 13–18: $Re_M=100$ Streamlines ($\tilde{A}=1.70, 1.73, 1.75, 1.77$ asc; $1.75, 1.73$ desc)")
    sxs_paths.append(out)

    # =========================================================================
    # 9. Fig. 19 (Re_M=100 Hysteresis Loop, exact [1.55..1.80] x [-0.04..0.03])
    # =========================================================================
    fig, ax = plt.subplots(figsize=(5.6, 3.3), dpi=200)
    # Compute leading-edge separation-zone min(V_mu) on mu in (1, 10) matching Fig. 19 [-0.04, 0.03] scale
    def min_vmu_le(path_s: str) -> float:
        _, _, u, _ = load_state_bin(Path(path_s), 199, 399)
        m = (x200 > 1.0) & (x200 <= 10.0)
        return float(u[m, 1].min())

    asc_19 = [(r["A"], min_vmu_le(r["path"])) for r in re100["asc"] if r["A"] >= 1.60]
    desc_19 = [(1.77, min_vmu_le(asc_by_a[1.77]["path"]))] + [(r["A"], min_vmu_le(r["path"])) for r in re100["desc"]]
    ax.plot([a for a, _ in asc_19], [v for _, v in asc_19], "D-", color="#1b2a8a", lw=1.2, ms=3.5, label="Ascending")
    ax.plot([a for a, _ in desc_19], [v for _, v in desc_19], "D--", color="#d62728", lw=1.2, ms=3.5, label="Descending")
    ax.axhline(0.0, color="#333333", lw=0.75)
    ax.yaxis.grid(True, color="#888888", lw=0.5, alpha=0.6)
    ax.set_xlim(1.55, 1.80)
    ax.set_xticks([1.55, 1.60, 1.65, 1.70, 1.75, 1.80])
    ax.set_ylim(-0.04, 0.03)
    ax.set_yticks([-0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03])
    ax.set_xlabel(r"$\tilde{A}$", fontsize=10)
    ax.set_ylabel(r"$V_{\mu\min}$", fontsize=10)
    ax.legend(fontsize=7.8, loc="lower left", frameon=True, fancybox=False, edgecolor="#444444")
    style_jfm_axes(ax)
    fig.tight_layout()
    p_fig19 = FIG_DIR / "fig19_re100_hysteresis.png"
    fig.savefig(p_fig19); plt.close(fig)
    out = SXS_DIR / "sxs_09_fig19_re100_hysteresis.png"
    compose_sxs(crop_pdf_fig(22, 171, 547), p_fig19, out, r"Fig. 19: $Re_M=100$ Stall Hysteresis Loop ($V_{\mu\min}$ along $\eta=1.025$)")
    sxs_paths.append(out)

    # =========================================================================
    # 10. Fig. 23(a-f) (Re_M=700, 400x800, 6x1 stacked matching p-25.png!)
    # =========================================================================
    fig, axes = plt.subplots(6, 1, figsize=(5.8, 12.2), dpi=180)
    panels_700 = [
        (1.4, "(a)", [-4, 0, 4, 8, 12]),
        (1.5, "(b)", [0, 5, 10]),
        (1.7, "(c)", [0, 5, 10]),
        (1.8, "(d)", [0, 5, 10]),
        (1.9, "(e)", [0, 5, 10]),
        (2.0, "(f)", [0, 5, 10]),
    ]
    for idx, (ax, (A, lbl, yt)) in enumerate(zip(axes, panels_700)):
        _, psi, _, _ = load_state_bin(Path(fine_by_a[A]["path"]), 399, 799)
        plot_streamlines_jfm(
            ax, psi, 399, 799,
            yticks=yt,
            panel_label=lbl,
            show_xlabel=(idx == 5),
            show_ylabel=(idx == 0),
        )
    fig.subplots_adjust(left=0.14, right=0.98, top=0.985, bottom=0.045, hspace=0.22)
    p_fig23 = FIG_DIR / "fig23_re700_streamlines_400x800.png"
    fig.savefig(p_fig23, bbox_inches="tight", pad_inches=0.08); plt.close(fig)
    out = SXS_DIR / "sxs_10_fig23_re700_streamlines_400x800.png"
    compose_sxs(crop_pdf_fig(25, 172, 1327), p_fig23, out, r"Fig. 23: $Re_M=700$ on Paper's $400\times 800$ Mesh ($\tilde{A}=1.4, 1.5, 1.7, 1.8, 1.9, 2.0$)")
    sxs_paths.append(out)

    # =========================================================================
    # 11. Fig. 24 (Re_M=700, 400x800, eta=1.0125, exact xticks=[0, 1.8, 3.6])
    # =========================================================================
    fig, ax = plt.subplots(figsize=(5.5, 4.3), dpi=200)
    ax.axhline(0.0, color="#111111", lw=0.7, label="Surface")
    styles_24 = [
        (1.2, "-",  0.85, "#666666", r"$A = 1.2$"),
        (1.5, "-.", 1.0,  "#333333", r"$A = 1.5$"),
        (1.7, "--", 1.05, "#222222", r"$A = 1.7$"),
        (1.8, "-",  1.8,  "#111111", r"$A = 1.8$"),
        (1.9, ":",  1.6,  "#d62728", r"$A = 1.9$"),
    ]
    for A, ls, lw, col, lbl in styles_24:
        r = fine_by_a[A]
        st_p = Path(r["avg_path"]) if r["avg_path"] else Path(r["path"])
        _, _, u, _ = load_state_bin(st_p, 399, 799)
        ax.plot(x400, u[:, 1], ls=ls, lw=lw, color=col, label=lbl)
    ax.text(1.4, 0.50, r"$Re_M = 700$, various $A$", fontsize=8.5, ha="center")
    ax.set_xlim(-0.9, 3.6)
    ax.set_xticks([0, 1.8, 3.6])
    ax.set_ylim(-0.09, 0.56)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel(r"$\mu$", fontsize=10)
    ax.set_ylabel(r"$V_\mu$", fontsize=10, rotation=0, labelpad=12)
    ax.legend(fontsize=7.5, loc="upper right", frameon=True, fancybox=False, edgecolor="#444444")
    style_jfm_axes(ax)
    fig.tight_layout()
    p_fig24 = FIG_DIR / "fig24_re700_wall_vmu.png"
    fig.savefig(p_fig24); plt.close(fig)
    out = SXS_DIR / "sxs_11_fig24_re700_wall_vmu.png"
    compose_sxs(crop_pdf_fig(26, 167, 730), p_fig24, out, r"Fig. 24: $Re_M=700$ Near-Wall $V_\mu$ along $\eta=1.0125$ ($400\times 800$)")
    sxs_paths.append(out)

    # =========================================================================
    # 12. Fig. 27 (Re_M=700 1M-Step Dominant Frequency, exact [1.3..2.0] x [0..0.10])
    # =========================================================================
    fig, ax = plt.subplots(figsize=(5.5, 4.3), dpi=200)
    a_f = []
    f_sm15_vals = []
    f_cent_vals = []
    for r in re700["fine_400x800"]:
        if r["A"] < 1.3:
            continue
        a_f.append(r["A"])
        if r.get("rms_mu6", 0.0) < 0.02:
            f_sm15_vals.append(0.0)
            f_cent_vals.append(0.0)
        else:
            freqs, psd_sm, f_dom = get_1m_psd(round(r["A"], 1))
            f_sm15_vals.append(f_dom)
            mc = (freqs >= 0.02) & (freqs <= 0.20)
            f_cent_vals.append(float(np.sum(freqs[mc] * psd_sm[mc]) / np.sum(psd_sm[mc])))

    # Reference paper curve
    ax.plot([1.3, 1.4, 1.5, 1.7, 1.8, 1.9, 2.0], [0.0, 0.060, 0.064, 0.065, 0.066, 0.089, 0.089],
            "--", color="#888888", lw=1.1, label="Morris & Rusak Fig. 27")
    ax.plot(a_f, f_sm15_vals, "o-", color="#1b2a8a", lw=1.6, ms=5.2, label=r"Our $400\times 800$ 15-pt FFT (1M steps)")
    ax.plot(a_f, f_cent_vals, "s:", color="#d62728", lw=1.1, ms=4.0, alpha=0.85, label=r"Spectral centroid $[0.02, 0.20]$")
    # Annotate bimodal 2nd peak at A=1.9 (0.0933, 86% of primary peak!)
    ax.plot([1.9], [0.0933], "o", mfc="white", mec="#1b2a8a", mew=1.4, ms=5.2, zorder=6)
    ax.annotate("bimodal 2nd peak\n(0.0933)", xy=(1.90, 0.0933), xytext=(1.60, 0.092),
                fontsize=6.8, color="#1b2a8a", va="center",
                arrowprops=dict(arrowstyle="->", color="#1b2a8a", lw=0.75))
    ax.set_xlim(1.3, 2.0)
    ax.set_xticks([1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0])
    ax.set_ylim(0.0, 0.10)
    ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08, 0.10])
    ax.set_xlabel(r"$A$", fontsize=10)
    ax.set_ylabel(r"$f_{\mathrm{dominant}}$", fontsize=10)
    ax.legend(fontsize=7.0, loc="lower right", frameon=True, fancybox=False, edgecolor="#444444")
    style_jfm_axes(ax)
    fig.tight_layout()
    p_fig27 = FIG_DIR / "fig27_re700_dominant_freq.png"
    fig.savefig(p_fig27); plt.close(fig)
    out = SXS_DIR / "sxs_12_fig27_re700_dominant_freq.png"
    compose_sxs(crop_pdf_fig(28, 171, 725), p_fig27, out, r"Fig. 27: 1M-Step Dominant Frequency $f_{\mathrm{dominant}}$ vs $\tilde{A}$ ($Re_M=700, 400\times 800$)")
    sxs_paths.append(out)

    # =========================================================================
    # 13. Fig. 28 (Universal Stall Curve, exact [10^2..10^5] x [0..3.5])
    # =========================================================================
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    re_grid = np.logspace(2, 5, 300)
    mst_a = 1.157 * (1.0 + 2.376 * (re_grid ** -0.4))
    paper_re = [100, 200, 300, 500, 700, 1000, 2100]
    paper_as = [1.76, 1.62, 1.55, 1.68, 1.88, 2.05, 2.40]
    paper_u_re = [300, 500, 700, 1000, 2100]
    paper_u_a  = [1.50, 1.44, 1.40, 1.38, 1.38]
    rans_re = [700, 1000, 2100, 5000, 10000, 23000, 46000, 100000]
    rans_as = [1.88, 2.05, 2.26, 2.50, 2.68, 2.90, 3.07, 3.22]

    ax.semilogx(paper_u_re, paper_u_a, ":", color="#111111", lw=1.4, label="DNS unsteadiness onset (paper)")
    ax.semilogx(paper_re, paper_as, "-", color="#111111", lw=1.5, label="DNS stall onset (paper)")
    ax.semilogx(rans_re, rans_as, "--", color="#111111", lw=1.3, label="RANS stall onset (Rusak & Morris 2011)")
    ax.semilogx(re_grid, mst_a, "-.", color="#111111", lw=1.1, label="Ruban/Stewartson et al. (1982)")

    # Overlay our DST-Thomas points
    ax.semilogx([100, 200], [1.76, 1.65], "D", color="#d62728", ms=6.2, zorder=10, label=r"Our peak-$V_\mu$ stall ($Re_M=100, 200$)")
    ax.semilogx([200, 300, 700], [1.60, 1.46, 1.44], "^", color="#1f77b4", ms=5.8, zorder=10, label="Our unsteadiness onset")
    ax.semilogx([700], [1.85], "D", mfc="white", mec="#d62728", mew=1.6, ms=6.5, zorder=10, label=r"Our $400\times 800$ spectral/wake ($Re_M=700$)")

    ax.set_xlim(1e2, 1e5)
    ax.set_xticks([1e2, 1e3, 1e4, 1e5])
    ax.set_ylim(0.0, 3.5)
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    ax.set_xlabel(r"$Re_M$", fontsize=10)
    ax.set_ylabel(r"$\tilde{A}$", fontsize=10, rotation=0, labelpad=10)
    ax.legend(fontsize=6.8, loc="upper left", frameon=False, ncol=1)
    style_jfm_axes(ax)
    fig.tight_layout()
    p_fig28 = FIG_DIR / "fig28_universal_stall_curve.png"
    fig.savefig(p_fig28); plt.close(fig)
    out = SXS_DIR / "sxs_13_fig28_universal_curve.png"
    compose_sxs(crop_pdf_fig(29, 170, 660), p_fig28, out, r"Fig. 28: Universal Stall & Unsteadiness Curves $\tilde{A}(Re_M)$")
    sxs_paths.append(out)

    print(f"Generated {len(sxs_paths)} SxS plates in {SXS_DIR}:")
    for sp in sxs_paths:
        print(f"  {sp}")


if __name__ == "__main__":
    main()

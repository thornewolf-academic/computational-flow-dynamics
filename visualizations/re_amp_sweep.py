"""Run a Reynolds/amplitude sweep, encode 2400-frame videos, and rank turbulence-like flow."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from PythonCFC.pfi_numba import run_numba
from PythonCFC.pfi_solver import SimulationConfig, initial_state, make_grid


REYNOLDS_VALUES = (1200, 1400, 1600, 1800, 2000)
AMPLITUDES = tuple(float(value) for value in np.geomspace(1.0e-3, 5.0e-2, 5))


@dataclass
class RunSummary:
    reynolds: int
    amplitude: float
    frames: int
    steps: int
    elapsed_seconds: float
    enstrophy: float
    palinstrophy: float
    temporal_rms: float
    spectral_entropy: float
    irregularity: float
    vortex_count: float
    max_abs_vorticity: float
    video: str
    turbulence_score: float = 0.0
    classification: str = "unclassified"


def _field_mapper(config: SimulationConfig, width: int, height: int):
    grid = make_grid(config)
    physical_x = np.linspace(-2.0, 16.0, width, dtype=np.float64)
    physical_y = np.linspace(8.0, -4.0, height, dtype=np.float64)
    xx, yy = np.meshgrid(physical_x, physical_y)
    radius = np.sqrt(xx * xx + yy * yy)
    xi = np.sign(yy) * np.sqrt(np.maximum(radius + xx, 0.0))
    eta = np.sqrt(np.maximum(radius - xx, 0.0))
    grid_i = np.clip((xi - config.xmin) / grid.dx, 0.0, config.nx + 1.0)
    grid_j = np.clip((eta - config.ymin) / grid.dy, 0.0, config.my + 1.0)
    i0 = np.floor(grid_i).astype(np.int32)
    j0 = np.floor(grid_j).astype(np.int32)
    i1 = np.minimum(i0 + 1, config.nx + 1)
    j1 = np.minimum(j0 + 1, config.my + 1)
    wi = (grid_i - i0).astype(np.float32)
    wj = (grid_j - j0).astype(np.float32)
    valid = (
        (xi >= config.xmin)
        & (xi <= config.xmax)
        & (eta >= config.ymin)
        & (eta <= config.ymax)
    )
    return i0, i1, j0, j1, wi, wj, valid, xi, eta


def _sample_bilinear(field: np.ndarray, mapper) -> np.ndarray:
    i0, i1, j0, j1, wi, wj, *_ = mapper
    return (
        field[i0, j0] * (1.0 - wi) * (1.0 - wj)
        + field[i1, j0] * wi * (1.0 - wj)
        + field[i0, j1] * (1.0 - wi) * wj
        + field[i1, j1] * wi * wj
    )


def _color_lut() -> np.ndarray:
    stops = np.array(
        [
            [35, 86, 163],
            [34, 168, 187],
            [155, 212, 177],
            [245, 217, 122],
            [255, 214, 102],
        ],
        dtype=np.float64,
    )
    positions = np.linspace(0.0, 1.0, len(stops))
    target = np.linspace(0.0, 1.0, 256)
    return np.column_stack(
        [np.interp(target, positions, stops[:, channel]) for channel in range(3)]
    ).astype(np.uint8)


def _font(size: int):
    try:
        return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size)
    except OSError:
        return ImageFont.load_default(size=size)


def _render_fast(state, config, timestep, mapper, lut) -> Image.Image:
    *_, valid, xi, eta = mapper
    speed = np.sqrt(state.u * state.u + state.v * state.v)
    sampled_speed = _sample_bilinear(speed, mapper)
    sampled_psi = _sample_bilinear(state.psi, mapper)
    indices = np.clip(sampled_speed / 1.75 * 255.0, 0, 255).astype(np.uint8)
    rgb = np.full((*valid.shape, 3), 255, dtype=np.uint8)
    rgb[valid] = lut[indices[valid]]

    # Dense streamline contours without re-triangulating the curvilinear grid.
    spacing = 0.235
    distance = np.abs(sampled_psi / spacing - np.rint(sampled_psi / spacing)) * spacing
    streamlines = valid & (distance < 0.014)
    rgb[streamlines] = (
        0.58 * rgb[streamlines] + 0.42 * np.array([67, 57, 79])
    ).astype(np.uint8)
    surface = valid & (eta < 1.035)
    rgb[surface] = np.array([36, 74, 80], dtype=np.uint8)

    grid = make_grid(config)
    jet_lo = grid.x[config.jet_start - 1]
    jet_hi = grid.x[config.jet_end - 1]
    jet = surface & (xi >= jet_lo) & (xi <= jet_hi)
    rgb[jet] = np.array([189, 61, 66], dtype=np.uint8)

    image = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    scale = image.width / 960.0
    title_font = _font(max(10, round(12 * scale)))
    detail_font = _font(max(9, round(11 * scale)))
    draw.rounded_rectangle(
        tuple(round(value * scale) for value in (12, 10, 500, 61)),
        radius=round(7 * scale),
        fill=(255, 255, 255, 208),
    )
    draw.text(
        (round(23 * scale), round(15 * scale)),
        "Synthetic-jet flow around a canonical parabola",
        font=title_font,
        fill=(28, 35, 41, 255),
    )
    draw.text(
        (round(23 * scale), round(36 * scale)),
        f"Re={config.reynolds:.0f}  amplitude={config.jet_amplitude:.5f}  "
        f"t={timestep * config.dt:.3f}  step={timestep:,}",
        font=detail_font,
        fill=(45, 54, 62, 255),
    )
    return image


def _metrics(state, previous_near, config):
    grid = make_grid(config)
    near = state.omega[1:-1, 1 : min(config.boundary_layers * 5, config.my + 1)]
    limited = np.clip(near, -100.0, 100.0)
    enstrophy = 0.5 * float(np.mean(limited * limited))
    grad_x = np.diff(limited, axis=0) / grid.dx
    grad_y = np.diff(limited, axis=1) / grid.dy
    palinstrophy = 0.5 * (float(np.mean(grad_x * grad_x)) + float(np.mean(grad_y * grad_y)))
    temporal_rms = 0.0 if previous_near is None else float(np.sqrt(np.mean((limited - previous_near) ** 2)))

    sampled = limited[::2, ::2]
    center = sampled[1:-1, 1:-1]
    magnitude = np.abs(center)
    extrema = magnitude > 0.5
    extrema &= magnitude > np.abs(sampled[:-2, 1:-1])
    extrema &= magnitude > np.abs(sampled[2:, 1:-1])
    extrema &= magnitude > np.abs(sampled[1:-1, :-2])
    extrema &= magnitude > np.abs(sampled[1:-1, 2:])
    vortex_count = int(np.count_nonzero(extrema))
    return enstrophy, palinstrophy, temporal_rms, vortex_count, float(np.max(np.abs(near))), limited.copy()


def _spectral_entropy(signal: np.ndarray) -> float:
    signal = signal - np.mean(signal)
    if not np.any(signal):
        return 0.0
    power = np.abs(np.fft.rfft(signal * np.hanning(len(signal)))) ** 2
    power = power[1:]
    total = np.sum(power)
    if total <= 0.0:
        return 0.0
    probability = power / total
    return float(-np.sum(probability * np.log(probability + 1.0e-30)) / np.log(len(probability)))


def _run_name(reynolds: int, amplitude: float) -> str:
    return f"re{reynolds}_amp{amplitude:.6f}".replace(".", "p")


def run_case(
    output_root: str,
    reynolds: int,
    amplitude: float,
    frames: int,
    steps_per_frame: int,
    fps: int,
    width: int,
    height: int,
    numba_threads: int,
    nx: int = 199,
    my: int = 399,
    boundary_layers: int = 20,
    jet_start: int = 120,
    jet_end: int = 130,
) -> dict:
    import numba

    numba.set_num_threads(numba_threads)
    root = Path(output_root)
    name = _run_name(reynolds, amplitude)
    case_dir = root / name
    case_dir.mkdir(parents=True, exist_ok=True)
    summary_path = case_dir / "summary.json"
    if summary_path.exists() and (case_dir / "flow.mp4").exists():
        return json.loads(summary_path.read_text())

    config = SimulationConfig(
        nx=nx,
        my=my,
        reynolds=float(reynolds),
        dt=0.001,
        tolerance=1.0e-5,
        boundary_layers=boundary_layers,
        jet_start=jet_start,
        jet_end=jet_end,
        jet_amplitude=amplitude,
        jet_frequency=0.06,
    )
    state = initial_state(config)
    scratch = (np.empty_like(state.omega), np.empty_like(state.psi))
    mapper = _field_mapper(config, width, height)
    lut = _color_lut()
    video_path = case_dir / "flow.mp4"
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required")
    encoder = subprocess.Popen(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-threads",
            "2",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            str(video_path),
        ],
        stdin=subprocess.PIPE,
    )
    started = time.perf_counter()
    completed = 0
    previous_near = None
    rows = []
    final_image = None
    try:
        for frame in range(frames):
            state = run_numba(
                config,
                steps_per_frame,
                state,
                start_timestep=completed,
                in_place=True,
                scratch=scratch,
            )
            completed += steps_per_frame
            enstrophy, palinstrophy, temporal_rms, vortices, max_omega, previous_near = _metrics(
                state, previous_near, config
            )
            rows.append((frame, completed, enstrophy, palinstrophy, temporal_rms, vortices, max_omega))
            final_image = _render_fast(state, config, completed, mapper, lut)
            assert encoder.stdin is not None
            encoder.stdin.write(np.asarray(final_image).tobytes())
    finally:
        if encoder.stdin is not None:
            encoder.stdin.close()
        return_code = encoder.wait()
        if return_code:
            raise RuntimeError(f"ffmpeg failed with status {return_code}")

    assert final_image is not None
    final_image.save(case_dir / "final.png")
    metrics_path = case_dir / "metrics.csv"
    with metrics_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["frame", "step", "enstrophy", "palinstrophy", "temporal_rms", "vortex_count", "max_abs_vorticity"]
        )
        writer.writerows(rows)

    tail = np.asarray(rows[len(rows) // 2 :], dtype=np.float64)
    enstrophy_signal = tail[:, 2]
    first_difference = np.diff(enstrophy_signal)
    irregularity = float(
        np.sqrt(np.mean(np.diff(first_difference) ** 2))
        / (np.sqrt(np.mean(first_difference**2)) + 1.0e-30)
    )
    summary = RunSummary(
        reynolds=reynolds,
        amplitude=amplitude,
        frames=frames,
        steps=completed,
        elapsed_seconds=time.perf_counter() - started,
        enstrophy=float(np.mean(tail[:, 2])),
        palinstrophy=float(np.mean(tail[:, 3])),
        temporal_rms=float(np.mean(tail[:, 4])),
        spectral_entropy=_spectral_entropy(enstrophy_signal),
        irregularity=irregularity,
        vortex_count=float(np.mean(tail[:, 5])),
        max_abs_vorticity=float(np.max(tail[:, 6])),
        video=str(video_path.resolve()),
    )
    summary_path.write_text(json.dumps(asdict(summary), indent=2))
    return asdict(summary)


def classify(results: list[dict]) -> list[dict]:
    feature_names = ("enstrophy", "palinstrophy", "temporal_rms", "vortex_count")
    feature_matrix = np.column_stack(
        [np.log10(np.asarray([row[name] for row in results]) + 1.0e-20) for name in feature_names]
        + [
            np.asarray([row["spectral_entropy"] for row in results]),
            np.asarray([row["irregularity"] for row in results]),
        ]
    )
    median = np.median(feature_matrix, axis=0)
    mad = np.median(np.abs(feature_matrix - median), axis=0) + 1.0e-12
    robust_z = (feature_matrix - median) / (1.4826 * mad)
    scores = np.mean(np.clip(robust_z, -4.0, 4.0), axis=1)
    upper = float(np.quantile(scores, 0.75))
    lower = float(np.quantile(scores, 0.4))
    for row, score in zip(results, scores, strict=True):
        row["turbulence_score"] = float(score)
        if score >= upper:
            row["classification"] = "turbulence-like"
        elif score >= lower:
            row["classification"] = "unsteady-vortical"
        else:
            row["classification"] = "laminar-or-periodic"
        case_summary = Path(row["video"]).parent / "summary.json"
        case_summary.write_text(json.dumps(row, indent=2))
    return sorted(results, key=lambda row: row["turbulence_score"], reverse=True)


def write_aggregate(output_root: Path, results: list[dict]) -> None:
    fields = list(results[0])
    with (output_root / "sweep_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    (output_root / "sweep_summary.json").write_text(json.dumps(results, indent=2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    score = np.empty((len(AMPLITUDES), len(REYNOLDS_VALUES)))
    labels = np.empty(score.shape, dtype=object)
    for row in results:
        ai = min(range(len(AMPLITUDES)), key=lambda index: abs(AMPLITUDES[index] - row["amplitude"]))
        ri = REYNOLDS_VALUES.index(row["reynolds"])
        score[ai, ri] = row["turbulence_score"]
        labels[ai, ri] = row["classification"]
    fig, ax = plt.subplots(figsize=(9, 6), dpi=160)
    image = ax.imshow(score, origin="lower", aspect="auto", cmap="magma")
    for ai in range(len(AMPLITUDES)):
        for ri in range(len(REYNOLDS_VALUES)):
            ax.text(ri, ai, f"{score[ai, ri]:.2f}\n{labels[ai, ri].split('-')[0]}", ha="center", va="center", color="white", fontsize=7)
    ax.set_xticks(range(len(REYNOLDS_VALUES)), REYNOLDS_VALUES)
    ax.set_yticks(range(len(AMPLITUDES)), [f"{value:.5f}" for value in AMPLITUDES])
    ax.set_xlabel("Reynolds number")
    ax.set_ylabel("jet amplitude")
    ax.set_title("Relative turbulence-like score (2-D numerical sweep)")
    fig.colorbar(image, ax=ax, label="robust multimetric score")
    fig.tight_layout()
    fig.savefig(output_root / "turbulence_map.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=2400)
    parser.add_argument("--steps-per-frame", type=int, default=10)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--numba-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/re_amp_sweep"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = [(reynolds, amplitude) for reynolds in REYNOLDS_VALUES for amplitude in AMPLITUDES]
    print(
        f"starting {len(cases)} cases, {args.frames} frames/case, "
        f"{args.frames * args.steps_per_frame:,} steps/case",
        flush=True,
    )
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                run_case,
                str(args.output_dir),
                reynolds,
                amplitude,
                args.frames,
                args.steps_per_frame,
                args.fps,
                args.width,
                args.height,
                args.numba_threads,
            ): (reynolds, amplitude)
            for reynolds, amplitude in cases
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            reynolds, amplitude = futures[future]
            result = future.result()
            results.append(result)
            print(
                f"completed {completed:02d}/{len(cases)}: Re={reynolds}, amp={amplitude:.6f}, "
                f"runtime={result['elapsed_seconds']:.1f}s",
                flush=True,
            )
    ranked = classify(results)
    write_aggregate(args.output_dir, ranked)
    print("top turbulence-like cases:", flush=True)
    for row in ranked[: max(5, math.ceil(len(ranked) * 0.25))]:
        print(
            f"  Re={row['reynolds']} amp={row['amplitude']:.6f} "
            f"score={row['turbulence_score']:.3f} {row['classification']}",
            flush=True,
        )


if __name__ == "__main__":
    main()

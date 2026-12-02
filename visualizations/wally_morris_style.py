"""Run Numba and render a Wally Morris-style synthetic-jet animation."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numba
import numpy as np

from PythonCFC.pfi_numba import run_numba
from PythonCFC.pfi_solver import FlowState, SimulationConfig, make_grid


WALLY_COLORS = LinearSegmentedColormap.from_list(
    "wally_flow",
    ["#2356a3", "#22a8bb", "#9bd4b1", "#f5d97a", "#ffd666"],
    N=256,
)


def render_frame(
    state: FlowState,
    config: SimulationConfig,
    timestep: int,
    output: Path,
) -> None:
    grid = make_grid(config)
    xi, eta = grid.x[:, None], grid.y[None, :]
    physical_x = 0.5 * (xi * xi - eta * eta)
    physical_y = xi * eta
    speed = np.sqrt(state.u * state.u + state.v * state.v)
    sample = np.s_[::2, ::2]

    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=100, facecolor="white")
    ax.contourf(
        physical_x[sample],
        physical_y[sample],
        speed[sample],
        levels=np.linspace(0.0, 1.25, 64),
        cmap=WALLY_COLORS,
        extend="max",
        antialiased=False,
    )
    ax.contour(
        physical_x[sample],
        physical_y[sample],
        state.psi[sample],
        levels=np.linspace(-0.5, 12.5, 56),
        colors="#43394f",
        linewidths=0.52,
        alpha=0.72,
    )

    # eta=1 is the canonical-parabola surface. The computational domain is
    # outside it, so the physical body is the white region to its right.
    surface_y = np.linspace(-4.5, 8.5, 900)
    surface_x = 0.5 * (surface_y * surface_y - 1.0)
    ax.fill_betweenx(surface_y, surface_x, 18.5, color="white", zorder=5)
    ax.plot(surface_x, surface_y, color="#244a50", linewidth=1.25, zorder=6)

    if config.jet_start is not None and config.jet_end is not None:
        jet_xi = grid.x[config.jet_start - 1 : config.jet_end]
        jet_surface_x = 0.5 * (jet_xi * jet_xi - 1.0)
        ax.plot(
            jet_surface_x,
            jet_xi,
            color="#bd3d42",
            linewidth=2.4,
            solid_capstyle="round",
            zorder=7,
        )

    ax.set_xlim(-2.0, 16.0)
    ax.set_ylim(-4.0, 8.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("physical x / H")
    ax.set_ylabel("physical y / H")
    ax.set_title("Synthetic-jet flow around a canonical parabola", loc="left", weight="bold")
    ax.text(
        0.99,
        0.985,
        f"Re = {config.reynolds:.0f}   t = {timestep * config.dt:.3f}   step = {timestep:,}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color="#28313a",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 3},
        zorder=10,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.7)
    fig.savefig(output, dpi=100)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=12_000)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/wally_morris_style"),
    )
    args = parser.parse_args()
    if args.steps < args.frames or args.steps % args.frames:
        raise ValueError("steps must be a positive multiple of frames")

    numba.set_num_threads(args.threads)
    config = SimulationConfig(
        dt=0.001,
        tolerance=1.0e-5,
        jet_start=120,
        jet_end=130,
        jet_amplitude=0.01,
        jet_frequency=0.06,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    steps_per_frame = args.steps // args.frames
    state: FlowState | None = None
    completed = 0
    started = time.perf_counter()

    for frame_index in range(args.frames):
        state = run_numba(
            config,
            steps_per_frame,
            state,
            start_timestep=completed,
        )
        completed += steps_per_frame
        frame_path = args.output_dir / f"frame_{frame_index:04d}.png"
        render_frame(state, config, completed, frame_path)
        print(
            f"frame {frame_index + 1:02d}/{args.frames}: step {completed:,} "
            f"({time.perf_counter() - started:.1f}s)",
            flush=True,
        )

    assert state is not None
    np.savez_compressed(
        args.output_dir / "final_state.npz",
        omega=state.omega,
        psi=state.psi,
        u=state.u,
        v=state.v,
    )
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(args.fps),
                "-i",
                str(args.output_dir / "frame_%04d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                str(args.output_dir / "canonical_parabola_flow.mp4"),
            ],
            check=True,
        )
    print(f"outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

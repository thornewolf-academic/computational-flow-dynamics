"""Render the three strongest sweep cases at four times the cells and pixels."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from visualizations.re_amp_sweep import run_case


TOP_CASES = ((2000, 0.05), (1800, 0.05), (1600, 0.05))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=2400)
    parser.add_argument("--steps-per-frame", type=int, default=10)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1280)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--numba-threads", type=int, default=4)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/re_amp_sweep_4x")
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Doubling both grid axes gives four times as many cells.  The wall layer
    # and jet indices scale with the mesh so their physical extents are unchanged.
    mesh = dict(nx=399, my=799, boundary_layers=40, jet_start=239, jet_end=259)
    started = time.perf_counter()
    print(
        f"starting {len(TOP_CASES)} high-detail cases on 401x801 arrays; "
        f"{args.frames:,} frames and {args.frames * args.steps_per_frame:,} steps/case",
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
                **mesh,
            ): (reynolds, amplitude)
            for reynolds, amplitude in TOP_CASES
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            reynolds, amplitude = futures[future]
            result = future.result()
            results.append(result)
            print(
                f"completed {completed}/{len(TOP_CASES)}: Re={reynolds}, "
                f"amp={amplitude:.6f}, runtime={result['elapsed_seconds']:.1f}s",
                flush=True,
            )

    results.sort(key=lambda row: row["reynolds"], reverse=True)
    aggregate = {
        "grid_shape_including_boundaries": [401, 801],
        "render_size": [args.width, args.height],
        "frames_per_case": args.frames,
        "steps_per_case": args.frames * args.steps_per_frame,
        "wall_seconds": time.perf_counter() - started,
        "cases": results,
    }
    (args.output_dir / "high_detail_summary.json").write_text(
        json.dumps(aggregate, indent=2)
    )
    print(f"all high-detail cases complete in {aggregate['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Enqueue and track all 165 reference, ablation, and factorial benchmark jobs via the FastAPI+SQLite server."""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from job_server.client import JobServerClient

ROOT = Path(__file__).resolve().parents[1]
FORTRAN_STD_MANIFEST = ROOT / "build" / "fortran_std" / "manifest.json"
FORTRAN_NUM_BIN = ROOT / "build" / "fortran_num" / "pfi_num"
UV_BIN = shutil.which("uv") or "/Users/thorn/.local/bin/uv"

SOLVERS = ("jacobi", "rbsor", "linesor", "mg", "dst_thomas", "dst2d")


def _uv_cmd(*module_args: str) -> list[str]:
    return [UV_BIN, "run", "--no-sync", "python", *module_args]


def build_reference_jobs() -> list[dict[str, Any]]:
    return [
        {
            "suite": "reference",
            "language": "fortran",
            "phase": "reference",
            "label": "F_ref_untouched",
            "flags": {"reference": "PFI95OMPL_fast.f90", "threads": 1},
            "command": _uv_cmd(
                "-m",
                "opt_suite.fortran_std.run_untouched_ref",
                "--repeats",
                "3",
                "--warmup",
                "1",
            ),
            "workdir": str(ROOT),
        },
        {
            "suite": "reference",
            "language": "python",
            "phase": "reference",
            "label": "P_ref_numpy",
            "flags": {"backend": "numpy"},
            "command": _uv_cmd(
                "-m",
                "opt_suite.python_std.ref_backends",
                "--backend",
                "numpy",
                "--repeats",
                "3",
                "--warmup",
                "1",
            ),
            "workdir": str(ROOT),
        },
        {
            "suite": "reference",
            "language": "python",
            "phase": "reference",
            "label": "P_ref_numba_default",
            "flags": {"backend": "numba", "threads": "default"},
            "command": _uv_cmd(
                "-m",
                "opt_suite.python_std.ref_backends",
                "--backend",
                "numba",
                "--repeats",
                "3",
                "--warmup",
                "1",
                "--label",
                "P_ref_numba_default",
            ),
            "workdir": str(ROOT),
        },
        {
            "suite": "reference",
            "language": "python",
            "phase": "reference",
            "label": "P_ref_numba_4t",
            "flags": {"backend": "numba", "threads": 4},
            "command": _uv_cmd(
                "-m",
                "opt_suite.python_std.ref_backends",
                "--backend",
                "numba",
                "--numba-threads",
                "4",
                "--repeats",
                "5",
                "--warmup",
                "1",
                "--label",
                "P_ref_numba_4t",
            ),
            "workdir": str(ROOT),
        },
        {
            "suite": "reference",
            "language": "python",
            "phase": "reference",
            "label": "P_ref_jax",
            "flags": {"backend": "jax"},
            "command": _uv_cmd(
                "-m",
                "opt_suite.python_std.ref_backends",
                "--backend",
                "jax",
                "--repeats",
                "3",
                "--warmup",
                "1",
            ),
            "workdir": str(ROOT),
        },
    ]


def build_fortran_std_jobs() -> list[dict[str, Any]]:
    manifest = json.loads(FORTRAN_STD_MANIFEST.read_text())
    jobs: list[dict[str, Any]] = []
    for variant in manifest["variants"]:
        flags = variant["flags"]
        # More repeats for fast multi-threaded variants, 5 for all Fortran binaries
        repeats = 7 if (flags["F1"] and flags["F4"]) else 5
        warmup = 2 if (flags["F1"] and flags["F4"]) else 1
        cmd = list(variant["command"]) + ["--repeats", str(repeats), "--warmup", str(warmup)]
        jobs.append(
            {
                "suite": "fortran-std",
                "language": "fortran",
                "phase": "standard",
                "label": variant["label"],
                "flags": flags,
                "command": cmd,
                "env": variant.get("env") or {},
                "workdir": str(ROOT),
            }
        )
    return jobs


def build_python_std_jobs() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for bits in itertools.product((0, 1), repeat=5):
        p1, p2, p3, p4, p5 = bits
        bitstr = "".join(str(b) for b in bits)
        label = f"P_std_{bitstr}"
        # Pure-NumPy (P3=0) takes ~1.2-2.0s/repeat -> 3 repeats; Numba (P3=1) -> 5-7 repeats
        if p3 == 0:
            repeats, warmup = 3, 1
        elif p4 and p5:
            repeats, warmup = 7, 2
        else:
            repeats, warmup = 5, 1
        cmd = _uv_cmd(
            "-m",
            "opt_suite.python_std.runner",
            "--p1",
            str(p1),
            "--p2",
            str(p2),
            "--p3",
            str(p3),
            "--p4",
            str(p4),
            "--p5",
            str(p5),
            "--repeats",
            str(repeats),
            "--warmup",
            str(warmup),
            "--label",
            label,
        )
        jobs.append(
            {
                "suite": "python-std",
                "language": "python",
                "phase": "standard",
                "label": label,
                "flags": {"P1": p1, "P2": p2, "P3": p3, "P4": p4, "P5": p5},
                "command": cmd,
                "workdir": str(ROOT),
            }
        )
    return jobs


def build_fortran_num_jobs() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for solver in SOLVERS:
        for extrap, mixed, flux in itertools.product((0, 1), repeat=3):
            label = f"F_num_{solver}_e{extrap}_m{mixed}_f{flux}"
            if solver in ("mg", "dst_thomas", "dst2d", "linesor"):
                repeats, warmup = 9, 2
            elif solver == "jacobi" and extrap == 1:
                repeats, warmup = 3, 1
            else:
                repeats, warmup = 5, 1
            cmd = [
                str(FORTRAN_NUM_BIN),
                "--solver",
                solver,
                "--extrap",
                str(extrap),
                "--mixed",
                str(mixed),
                "--flux",
                str(flux),
                "--repeats",
                str(repeats),
                "--warmup",
                str(warmup),
                "--steps",
                "20",
                "--label",
                label,
            ]
            jobs.append(
                {
                    "suite": "fortran-num",
                    "language": "fortran",
                    "phase": "numerical",
                    "label": label,
                    "flags": {
                        "solver": solver,
                        "N1_extrap": extrap,
                        "N2_mixed_fp32": mixed,
                        "N3_flux_fuse": flux,
                    },
                    "command": cmd,
                    "workdir": str(ROOT),
                }
            )
    return jobs


def build_python_num_jobs() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for solver in SOLVERS:
        for extrap, mixed, flux in itertools.product((0, 1), repeat=3):
            label = f"P_num_{solver}_e{extrap}_m{mixed}_f{flux}"
            if solver in ("mg", "dst_thomas", "dst2d", "linesor"):
                repeats, warmup = 9, 2
            elif solver == "jacobi" and extrap == 1:
                repeats, warmup = 3, 1
            else:
                repeats, warmup = 5, 1
            cmd = _uv_cmd(
                "-m",
                "opt_suite.python_num.runner",
                "--solver",
                solver,
                "--extrap",
                str(extrap),
                "--mixed",
                str(mixed),
                "--flux",
                str(flux),
                "--repeats",
                str(repeats),
                "--warmup",
                str(warmup),
                "--steps",
                "20",
                "--label",
                label,
            )
            jobs.append(
                {
                    "suite": "python-num",
                    "language": "python",
                    "phase": "numerical",
                    "label": label,
                    "flags": {
                        "solver": solver,
                        "N1_extrap": extrap,
                        "N2_mixed_fp32": mixed,
                        "N3_flux_fuse": flux,
                    },
                    "command": cmd,
                    "workdir": str(ROOT),
                }
            )
    return jobs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["reference", "fortran-std", "python-std", "fortran-num", "python-num"],
        choices=["reference", "fortran-std", "python-std", "fortran-num", "python-num"],
    )
    parser.add_argument("--clear", action="store_true", help="Clear existing jobs before enqueueing")
    parser.add_argument("--wait", action="store_true", help="Block until all submitted suites finish")
    args = parser.parse_args(argv)

    builders = {
        "reference": build_reference_jobs,
        "fortran-std": build_fortran_std_jobs,
        "python-std": build_python_std_jobs,
        "fortran-num": build_fortran_num_jobs,
        "python-num": build_python_num_jobs,
    }

    with JobServerClient(base_url=args.base_url, timeout=60.0) as client:
        health = client.health()
        print(f"Connected to job server: {json.dumps(health)}", flush=True)
        if args.clear:
            client.clear_jobs(confirm=True)
            print("Cleared existing jobs table.", flush=True)

        total_submitted = 0
        for suite in args.suites:
            batch = builders[suite]()
            created = client.submit_batch(batch)
            count = created.get("count", len(batch)) if isinstance(created, dict) else len(created)
            total_submitted += count
            print(f"Enqueued suite '{suite}': {count} jobs", flush=True)

        print(f"Total enqueued: {total_submitted} jobs", flush=True)

        if args.wait:
            t0 = time.perf_counter()
            last_report = ""
            while True:
                h = client.health()
                counts = h.get("counts", {})
                done = counts.get("completed", 0) + counts.get("failed", 0) + counts.get("cancelled", 0)
                total = counts.get("total", 0)
                running = counts.get("running", 0)
                queued = counts.get("queued", 0)
                elapsed = time.perf_counter() - t0
                running_jobs = client.list_jobs(status="running")
                active_str = ""
                if running_jobs:
                    rj = running_jobs[0]
                    active_str = f" | active={rj['label']} ({rj['progress']:.0f}% {rj.get('progress_detail') or ''})"
                line = (
                    f"[{elapsed:6.1f}s] completed={counts.get('completed',0)}/{total} "
                    f"running={running} queued={queued} failed={counts.get('failed',0)}{active_str}"
                )
                if line != last_report:
                    print(line, flush=True)
                    last_report = line
                if total > 0 and running == 0 and queued == 0:
                    break
                time.sleep(2.0)

            summary = client.summary()
            print("\n=== SERVER SUMMARY ===", flush=True)
            print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

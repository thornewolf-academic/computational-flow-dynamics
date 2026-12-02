"""Build all 2^5 = 32 Phase 1 Fortran standard optimization variants in parallel.

Compiles ``opt_suite/fortran_std/pfi_std.F90`` into
``build/fortran_std/pfi_std_<f1><f2><f3><f4><f5>`` and emits
``build/fortran_std/manifest.json`` describing every binary, its flags,
compiler options, optimal ``OMP_NUM_THREADS``, and invocation command.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC_FILE = Path(__file__).resolve().parent / "pfi_std.F90"
BUILD_DIR = ROOT / "build" / "fortran_std"
MANIFEST_PATH = BUILD_DIR / "manifest.json"
JACOBI_REF_BIN = ROOT / "build" / "ref_states" / "jacobi_tol1e6_ref.bin"
EXACT_REF_BIN = ROOT / "build" / "ref_states" / "exact_dst_ref.bin"

# Empirically tuned on Apple M4 Max (12 P-cores + 4 E-cores):
# T=10 hits ~27.0ms median with 0.0% preemption jitter (all threads on P-cores).
DEFAULT_OPTIMAL_OMP_THREADS = 10

FLAGS_META: dict[str, dict[str, str]] = {
    "F1": {
        "define": "F1_LOOP_ORDER",
        "name": "Column-major loop order + inline U/V + remove inner-loop minval/maxval",
    },
    "F2": {
        "define": "F2_PRECOMP_ALG",
        "name": "Precomputed reciprocal tables, Jacobi RHS, and jet wall primitives",
    },
    "F3": {
        "define": "F3_PINGPONG",
        "name": "Zero-copy pointer ping-pong double buffering + branchless max reduction",
    },
    "F4": {
        "define": "F4_OPENMP",
        "name": "Hoisted race-free multi-threaded OpenMP + SIMD + atomic spin-barrier",
    },
    "F5": {
        "define": "F5_COMPILER",
        "name": "Aggressive native compiler flags (-O3 -mcpu=native -flto -funroll-loops -ffp-contract=fast)",
    },
}

F5_OFF_FLAGS = ["-O2", "-ffree-line-length-none"]
F5_ON_FLAGS = [
    "-O3",
    "-mcpu=native",
    "-flto",
    "-funroll-loops",
    "-fno-math-errno",
    "-fno-trapping-math",
    "-ffp-contract=fast",
    "-ffree-line-length-none",
]


def variant_compile_spec(
    f1: int, f2: int, f3: int, f4: int, f5: int, compiler: str = "gfortran"
) -> dict[str, Any]:
    bits = f"{f1}{f2}{f3}{f4}{f5}"
    label = f"F_std_{bits}"
    binary = BUILD_DIR / f"pfi_std_{bits}"

    cflags = list(F5_ON_FLAGS if f5 else F5_OFF_FLAGS)
    if f4:
        cflags.append("-fopenmp")

    defines: list[str] = []
    for bit, key in zip((f1, f2, f3, f4, f5), ("F1", "F2", "F3", "F4", "F5")):
        if bit:
            defines.append(f"-D{FLAGS_META[key]['define']}")

    cmd = [compiler, *cflags, *defines, str(SRC_FILE), "-o", str(binary)]
    return {
        "bits": bits,
        "label": label,
        "flags": {"F1": f1, "F2": f2, "F3": f3, "F4": f4, "F5": f5},
        "binary": str(binary),
        "compiler_flags": " ".join(cflags),
        "defines": defines,
        "compile_cmd": cmd,
    }


def _compile_one(spec: dict[str, Any]) -> tuple[dict[str, Any], float, str]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        spec["compile_cmd"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Compilation failed for {spec['label']}:\n"
            f"CMD: {' '.join(spec['compile_cmd'])}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return spec, dt, proc.stderr.strip()


def tune_omp_threads(
    binary_11111: Path,
    candidates: tuple[int, ...] = (2, 4, 6, 8, 10, 12),
    repeats: int = 7,
    warmup: int = 2,
) -> tuple[int, dict[str, Any]]:
    """Empirically find the optimal OMP_NUM_THREADS for F_std_11111.

    Uses mean-aware tie-breaking so a thread count that saturates every P-core
    and suffers OS preemption spikes does not beat a virtually identical,
    zero-jitter thread count.
    """
    results: dict[str, Any] = {}
    for nt in candidates:
        env = {**os.environ, "OMP_NUM_THREADS": str(nt)}
        proc = subprocess.run(
            [
                str(binary_11111),
                "--repeats",
                str(repeats),
                "--warmup",
                str(warmup),
                "--jacobi-ref",
                str(JACOBI_REF_BIN),
                "--exact-ref",
                str(EXACT_REF_BIN),
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        res_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("@@RESULT ")]
        if not res_line:
            raise RuntimeError(f"Missing @@RESULT line during thread tuning for T={nt}")
        payload = json.loads(res_line[-1][len("@@RESULT ") :])
        results[str(nt)] = {
            "median_seconds": payload["median_seconds"],
            "min_seconds": payload["min_seconds"],
            "mean_seconds": payload["mean_seconds"],
            "psi_iterations_total": payload["psi_iterations_total"],
            "max_err_vs_jacobi_ref": payload["max_err_vs_jacobi_ref"],
        }

    # Pick lowest score combining median (70%) and mean (30%) so both peak speed
    # and run-to-run stability (low jitter) are rewarded.
    best_nt = min(
        candidates,
        key=lambda nt: 0.7 * results[str(nt)]["median_seconds"]
        + 0.3 * results[str(nt)]["mean_seconds"],
    )
    return int(best_nt), results


def get_compiler_version(compiler: str) -> str:
    proc = subprocess.run([compiler, "--version"], capture_output=True, text=True, check=True)
    return proc.stdout.splitlines()[0].strip()


def build_all(
    workers: int | None = None,
    tune_threads: bool = True,
    omp_threads_override: int | None = None,
    verify: bool = False,
) -> dict[str, Any]:
    compiler = shutil.which("gfortran")
    if compiler is None:
        raise RuntimeError("gfortran not found in PATH")

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        variant_compile_spec(*bits, compiler=compiler)
        for bits in itertools.product((0, 1), repeat=5)
    ]

    max_workers = workers or min(8, os.cpu_count() or 4)
    t_start = time.perf_counter()
    warnings_count = 0
    built_specs: dict[str, dict[str, Any]] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_compile_one, spec) for spec in specs]
        for fut in as_completed(futs):
            spec, dt, stderr = fut.result()
            built_specs[spec["bits"]] = spec
            if stderr:
                warnings_count += 1
                print(f"[WARN] {spec['label']}: {stderr}", file=sys.stderr)

    build_wall = time.perf_counter() - t_start
    print(
        f"Built {len(built_specs)}/32 binaries in {build_wall:.2f}s "
        f"(warnings={warnings_count}) -> {BUILD_DIR}"
    )

    tuning_results: dict[str, Any] = {}
    if omp_threads_override is not None:
        optimal_threads = omp_threads_override
    elif tune_threads:
        binary_11111 = Path(built_specs["11111"]["binary"])
        optimal_threads, tuning_results = tune_omp_threads(binary_11111)
        print(f"Empirical OMP_NUM_THREADS tuning on F_std_11111 -> optimal={optimal_threads}")
        for nt_str, vals in tuning_results.items():
            print(
                f"  T={int(nt_str):2d}: median={vals['median_seconds']*1000:6.2f}ms  "
                f"min={vals['min_seconds']*1000:6.2f}ms  mean={vals['mean_seconds']*1000:6.2f}ms"
            )
    else:
        optimal_threads = DEFAULT_OPTIMAL_OMP_THREADS

    variants_manifest: list[dict[str, Any]] = []
    for bits in sorted(built_specs.keys()):
        spec = built_specs[bits]
        uses_omp = bool(spec["flags"]["F4"])
        threads = optimal_threads if uses_omp else 1
        env = {"OMP_NUM_THREADS": str(optimal_threads)} if uses_omp else {}
        variants_manifest.append(
            {
                "bits": bits,
                "label": spec["label"],
                "flags": spec["flags"],
                "binary": spec["binary"],
                "compiler_flags": spec["compiler_flags"],
                "defines": spec["defines"],
                "threads": threads,
                "env": env,
                "command": [
                    spec["binary"],
                    "--label",
                    spec["label"],
                    "--jacobi-ref",
                    str(JACOBI_REF_BIN),
                    "--exact-ref",
                    str(EXACT_REF_BIN),
                ],
            }
        )

    manifest: dict[str, Any] = {
        "suite": "fortran_std",
        "language": "fortran",
        "phase": "standard",
        "compiler": get_compiler_version(compiler),
        "source": str(SRC_FILE),
        "build_dir": str(BUILD_DIR),
        "optimal_omp_threads": optimal_threads,
        "thread_tuning_results": tuning_results,
        "flags_meta": FLAGS_META,
        "variants": variants_manifest,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote manifest -> {MANIFEST_PATH}")

    if verify:
        verify_all(manifest)

    return manifest


def verify_all(manifest: dict[str, Any], repeats: int = 1, warmup: int = 0) -> list[dict[str, Any]]:
    """Run and verify all 32 binaries against the Jacobi reference state."""
    results: list[dict[str, Any]] = []
    failures: list[str] = []
    for var in manifest["variants"]:
        env = {**os.environ, **var["env"]}
        cmd = [*var["command"], "--repeats", str(repeats), "--warmup", str(warmup)]
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            failures.append(f"{var['label']}: rc={proc.returncode} stderr={proc.stderr}")
            continue
        res_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("@@RESULT ")]
        prog_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("@@PROGRESS ")]
        if not res_lines or not prog_lines:
            failures.append(f"{var['label']}: missing @@PROGRESS or @@RESULT")
            continue
        # Validate every JSON line parses cleanly
        for pl in prog_lines:
            json.loads(pl[len("@@PROGRESS ") :])
        payload = json.loads(res_lines[-1][len("@@RESULT ") :])
        results.append(payload)

        iters = payload["psi_iterations_total"]
        err_j = payload["max_err_vs_jacobi_ref"]
        ok_iters = abs(iters - 6396) <= 2
        ok_err = 0.0 <= err_j < 1.0e-10
        status = "PASS" if (ok_iters and ok_err) else "FAIL"
        print(
            f"  [{status}] {var['label']} (T={payload['extra']['threads']:2d}): "
            f"median={payload['median_seconds']*1000:7.2f}ms  "
            f"iters={iters}  err_jacobi={err_j:.2e}  res={payload['final_poisson_residual']:.2e}"
        )
        if not (ok_iters and ok_err):
            failures.append(
                f"{var['label']}: iters={iters}, max_err_vs_jacobi_ref={err_j:.3e}"
            )

    if failures:
        raise RuntimeError("Verification failures:\n" + "\n".join(failures))
    print(f"All {len(results)}/32 binaries PASSED verification (iters==6396, err<1e-10)!")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Build all 32 Phase 1 Fortran standard variants.")
    parser.add_argument("--workers", type=int, default=None, help="Parallel compile workers.")
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Skip empirical OMP_NUM_THREADS tuning and use default.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Override OMP_NUM_THREADS recorded in manifest.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run all 32 binaries after building and check accuracy & iterations.",
    )
    args = parser.parse_args()
    build_all(
        workers=args.workers,
        tune_threads=not args.no_tune,
        omp_threads_override=args.threads,
        verify=args.verify,
    )


if __name__ == "__main__":
    main()

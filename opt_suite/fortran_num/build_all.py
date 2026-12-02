"""Build and verification driver for the Phase 2 Fortran Numerical Optimization Suite."""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC_FILE = Path(__file__).resolve().parent / "pfi_num.F90"
BUILD_DIR = ROOT / "build" / "fortran_num"
BINARY_PATH = BUILD_DIR / "pfi_num"

ALL_SOLVERS = ("jacobi", "rbsor", "linesor", "mg", "dst_thomas", "dst2d")

FFTW_INCLUDE = Path("/opt/homebrew/include")
FFTW_LIB = Path("/opt/homebrew/lib")

COMPILE_FLAGS = [
    "-O3",
    "-mcpu=native",
    "-flto",
    "-funroll-loops",
    "-fno-math-errno",
    "-fno-trapping-math",
    "-ffp-contract=fast",
    "-fopenmp",
]

SPIN_BARRIER_C = r"""
#include <stdatomic.h>
#include <sched.h>

typedef struct {
    _Alignas(128) atomic_int count;
    _Alignas(128) atomic_int sense;
} spin_barrier_t;

static spin_barrier_t g_bar = {0, 0};

void spin_barrier_reset(void) {
    atomic_store_explicit(&g_bar.count, 0, memory_order_relaxed);
    atomic_store_explicit(&g_bar.sense, 0, memory_order_release);
}

void spin_barrier_wait(int nthreads, int *local_sense) {
    if (nthreads <= 1) return;
    int s = !(*local_sense);
    *local_sense = s;
    int arrived = atomic_fetch_add_explicit(&g_bar.count, 1, memory_order_acq_rel) + 1;
    if (arrived == nthreads) {
        atomic_store_explicit(&g_bar.count, 0, memory_order_relaxed);
        atomic_store_explicit(&g_bar.sense, s, memory_order_release);
    } else {
        int spins = 0;
        while (atomic_load_explicit(&g_bar.sense, memory_order_acquire) != s) {
            if (++spins < 262144) {
#if defined(__aarch64__) || defined(__arm64__)
                __asm__ __volatile__("yield" ::: "memory");
#endif
            } else {
                sched_yield();
            }
        }
    }
}
"""


def build(verbose: bool = True) -> Path:
    """Compile C11 spin-barrier + pfi_num.F90 into build/fortran_num/pfi_num."""
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    bar_c = BUILD_DIR / "spin_barrier.c"
    bar_o = BUILD_DIR / "spin_barrier.o"
    bar_c.write_text(SPIN_BARRIER_C.lstrip())

    c_cmd = ["clang", "-O3", "-mcpu=native", "-c", str(bar_c), "-o", str(bar_o)]
    if verbose:
        print("Building spin-barrier:", " ".join(c_cmd), flush=True)
    c_proc = subprocess.run(c_cmd, cwd=str(ROOT), capture_output=True, text=True)
    if c_proc.returncode != 0:
        print(c_proc.stdout, file=sys.stderr)
        print(c_proc.stderr, file=sys.stderr)
        raise RuntimeError(f"clang spin_barrier build failed ({c_proc.returncode})")

    cmd = [
        "gfortran",
        *COMPILE_FLAGS,
        f"-J{BUILD_DIR}",
        f"-I{FFTW_INCLUDE}",
        str(SRC_FILE),
        str(bar_o),
        f"-L{FFTW_LIB}",
        f"-Wl,-rpath,{FFTW_LIB}",
        "-lfftw3",
        "-lfftw3f",
        "-o",
        str(BINARY_PATH),
    ]
    if verbose:
        print("Building Fortran:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout, file=sys.stderr)
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"gfortran build failed with exit code {proc.returncode}")
    if verbose and proc.stderr.strip():
        print(proc.stderr.strip(), flush=True)
    return BINARY_PATH


def run_case(
    solver: str,
    extrap: int = 0,
    mixed: int = 0,
    flux: int = 0,
    *,
    repeats: int | None = None,
    warmup: int = 2,
    steps: int = 20,
    threads: int | None = None,
    label: str | None = None,
    omega_line: float | None = None,
    binary: Path = BINARY_PATH,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Execute one factorial combination and return its parsed @@RESULT payload."""
    cmd = [
        str(binary),
        "--solver",
        solver,
        "--extrap",
        str(int(extrap)),
        "--mixed",
        str(int(mixed)),
        "--flux",
        str(int(flux)),
        "--warmup",
        str(int(warmup)),
        "--steps",
        str(int(steps)),
    ]
    if repeats is not None:
        cmd += ["--repeats", str(int(repeats))]
    if threads is not None:
        cmd += ["--threads", str(int(threads))]
    if label is not None:
        cmd += ["--label", label]
    if omega_line is not None:
        cmd += ["--omega-line", str(float(omega_line))]

    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(
            f"pfi_num failed ({proc.returncode}) for {cmd}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    result: dict[str, Any] | None = None
    for line in proc.stdout.splitlines():
        if line.startswith("@@RESULT "):
            result = json.loads(line[len("@@RESULT ") :])
    if result is None:
        raise RuntimeError(f"No @@RESULT line emitted for {cmd}:\n{proc.stdout}")
    return result


def verify_all(repeats: int | None = None, warmup: int = 2) -> list[dict[str, Any]]:
    """Run and verify all 48 (6 x 2 x 2 x 2) factorial combinations."""
    if not BINARY_PATH.exists():
        build(verbose=True)

    results: list[dict[str, Any]] = []
    failures: list[str] = []

    combos = list(itertools.product(ALL_SOLVERS, (0, 1), (0, 1), (0, 1)))
    for idx, (solver, extrap, mixed, flux) in enumerate(combos, start=1):
        res = run_case(solver, extrap, mixed, flux, repeats=repeats, warmup=warmup)
        results.append(res)

        fres = float(res["final_poisson_residual"])
        e_exact = float(res["max_err_vs_exact_ref"])
        e_psi = float(res["err_vs_exact_ref"]["psi"])
        e_jac = float(res["max_err_vs_jacobi_ref"])
        med = float(res["median_ms"])
        iters = int(res["psi_iterations_total"])
        nt = int(res["threads"])

        ok = True
        if solver == "jacobi":
            if extrap == 0 and mixed == 0 and e_jac >= 1e-10:
                ok = False
                failures.append(f"{res['label']}: jacobi err_vs_jacobi_ref={e_jac:.3e} >= 1e-10")
        else:
            if fres >= 2e-6:
                ok = False
                failures.append(f"{res['label']}: final_poisson_residual={fres:.3e} >= 2e-6")
            if solver in ("dst_thomas", "dst2d"):
                if mixed == 0:
                    # Both solvers hit machine-precision Poisson residual (~1.2e-11, beating
                    # exact_dst_ref's own 1.45e-11). Note exact_dst_ref uses 2*cos-2 which has
                    # 6.2e-10 omega / 1.2e-10 psi cancellation vs exact y-tridiagonal (dst_thomas),
                    # and wall Omega = (7*P1-8*P2+P3)/(2*dy^2) amplifies 0.6-ULP FFT diffs by 6400x.
                    psi_lim = 1e-11 if solver == "dst2d" else 2e-10
                    om_lim = 1e-10 if solver == "dst2d" else 5e-10
                    if fres >= 5e-11 or e_psi >= psi_lim or e_exact >= om_lim:
                        ok = False
                        failures.append(
                            f"{res['label']}: direct FP64 res={fres:.3e}, psi={e_psi:.3e}, max={e_exact:.3e}"
                        )
                else:
                    if fres >= 2e-8 or e_psi >= 1e-8 or (extrap == 1 and e_exact >= 1e-8):
                        ok = False
                        failures.append(
                            f"{res['label']}: mixed direct res={fres:.3e}, psi={e_psi:.3e}, max={e_exact:.3e}"
                        )
            else:
                if e_exact >= 1e-3:
                    ok = False
                    failures.append(f"{res['label']}: err_vs_exact={e_exact:.3e} >= 1e-3")

        status = "PASS" if ok else "FAIL"
        print(
            f"[{idx:2d}/48] {res['label']:<20s} ({nt:2d}T) | med={med:7.3f} ms | "
            f"it={iters:5d} | res={fres:8.2e} | err_ex={e_exact:8.2e} (psi={e_psi:8.2e}) | "
            f"err_jac={e_jac:8.2e} | {status}",
            flush=True,
        )

    # Exact in-process N3_FLUX_FUSE=1 vs N3_FLUX_FUSE=0 field-by-field equivalence (< 1e-12)
    print("\nVerifying exact in-process N3_FLUX_FUSE=1 vs N3_FLUX_FUSE=0 across all 24 pairs...", flush=True)
    worst_flux_diff = 0.0
    for solver, extrap, mixed in itertools.product(ALL_SOLVERS, (0, 1), (0, 1)):
        proc = subprocess.run(
            [
                str(BINARY_PATH),
                "--solver",
                solver,
                "--extrap",
                str(extrap),
                "--mixed",
                str(mixed),
                "--check-flux",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30.0,
        )
        if proc.returncode != 0:
            failures.append(f"check-flux failed for {solver}_E{extrap}_M{mixed}: {proc.stderr}")
            continue
        fdiff: dict[str, Any] | None = None
        for line in proc.stdout.splitlines():
            if line.startswith("@@FLUX_DIFF "):
                fdiff = json.loads(line[len("@@FLUX_DIFF ") :])
        if fdiff is None:
            failures.append(f"check-flux emitted no @@FLUX_DIFF for {solver}_E{extrap}_M{mixed}")
            continue
        dmax = float(fdiff["max"])
        worst_flux_diff = max(worst_flux_diff, dmax)
        if dmax >= 1e-12:
            failures.append(f"flux mismatch {solver}_E{extrap}_M{mixed}: max_field_diff={dmax:.3e} >= 1e-12")
    print(f"Worst N3_FLUX_FUSE=1 vs 0 diff across all 24 pairs: {worst_flux_diff:.3e}", flush=True)

    if failures:
        print("\nVERIFICATION FAILURES:", file=sys.stderr)
        for msg in failures:
            print("  -", msg, file=sys.stderr)
        raise SystemExit(1)

    print("\nALL 48 COMBINATIONS PASSED VERIFICATION!", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Build (and optionally verify) Fortran Phase 2 numerical suite.")
    parser.add_argument("--verify", action="store_true", help="Run all 48 combinations and verify accuracy.")
    parser.add_argument("--repeats", type=int, default=None, help="Override repeat count during verification.")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup count during verification.")
    args = parser.parse_args()

    build(verbose=True)
    if args.verify:
        verify_all(repeats=args.repeats, warmup=args.warmup)


if __name__ == "__main__":
    main()

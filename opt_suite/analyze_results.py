"""Analyze SQLite benchmark results into ablation, factorial, and interaction tables."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "build" / "jobs.db"
OUT_JSON = ROOT / "build" / "ablation_factorial_summary.json"
OUT_MD = ROOT / "build" / "ablation_factorial_report.md"


def load_jobs(db_path: Path) -> list[dict[str, Any]]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM jobs ORDER BY id ASC").fetchall()
    conn.close()
    jobs = []
    for row in rows:
        d = dict(row)
        d["flags"] = json.loads(d["flags_json"]) if d["flags_json"] else {}
        d["metrics"] = json.loads(d["metrics_json"]) if d["metrics_json"] else {}
        jobs.append(d)
    return jobs


def fmt_ms(sec: float | None) -> str:
    if sec is None:
        return "—"
    return f"{sec * 1000.0:.3f}"


def fmt_x(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.2f}×"


def fmt_sci(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.2e}"


def geometric_mean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def compute_main_and_2way_effects(
    jobs: list[dict[str, Any]], flag_keys: list[str]
) -> dict[str, Any]:
    """Compute geometric-mean speedup factor for each main effect and 2-way interaction."""
    by_tuple = {}
    for j in jobs:
        t = tuple(int(j["flags"][k]) for k in flag_keys)
        by_tuple[t] = j["median_seconds"]

    main_effects = {}
    for idx, k in enumerate(flag_keys):
        ratios = []
        for t, val_on in by_tuple.items():
            if t[idx] == 1:
                t_off = list(t)
                t_off[idx] = 0
                val_off = by_tuple.get(tuple(t_off))
                if val_off and val_on:
                    ratios.append(val_off / val_on)
        main_effects[k] = {
            "geomean_speedup": geometric_mean(ratios) if ratios else 1.0,
            "min_speedup": min(ratios) if ratios else 1.0,
            "max_speedup": max(ratios) if ratios else 1.0,
        }

    # 2-way interaction: ratio of (speedup of B when A=1) / (speedup of B when A=0)
    # > 1.0 indicates positive synergy; < 1.0 indicates redundancy/interference
    interactions = {}
    for i in range(len(flag_keys)):
        for j_idx in range(i + 1, len(flag_keys)):
            ka, kb = flag_keys[i], flag_keys[j_idx]
            synergies = []
            for t, v11 in by_tuple.items():
                if t[i] == 1 and t[j_idx] == 1:
                    t10 = list(t); t10[j_idx] = 0
                    t01 = list(t); t01[i] = 0
                    t00 = list(t); t00[i] = 0; t00[j_idx] = 0
                    v10 = by_tuple.get(tuple(t10))
                    v01 = by_tuple.get(tuple(t01))
                    v00 = by_tuple.get(tuple(t00))
                    if v10 and v01 and v00 and v11:
                        # (v10/v11) / (v00/v01) = (v10 * v01) / (v11 * v00)
                        synergies.append((v10 * v01) / (v11 * v00))
            interactions[f"{ka}*{kb}"] = geometric_mean(synergies) if synergies else 1.0

    return {"main_effects": main_effects, "two_way_synergy": interactions}


def render_std_section(
    title: str,
    jobs: list[dict[str, Any]],
    flag_keys: list[str],
    flag_names: dict[str, str],
    ref_baseline_sec: float,
    ref_baseline_label: str,
) -> tuple[str, dict[str, Any]]:
    by_bits = {
        "".join(str(int(j["flags"][k])) for k in flag_keys): j
        for j in jobs
    }
    base = by_bits["00000"]
    full = by_bits["11111"]
    base_sec = base["median_seconds"]
    full_sec = full["median_seconds"]
    effects = compute_main_and_2way_effects(jobs, flag_keys)

    lines: list[str] = [f"## {title}", ""]

    # 1. One-at-a-time Ablation (Additive from 00000 + Leave-One-Out from 11111)
    lines.append("### One-at-a-Time Ablation & Leave-One-Out Contributions")
    lines.append("")
    lines.append(
        "| Factor | Description | Solo (`+1` from `00000`) ms | Solo Speedup | Leave-One-Out (`-1` from `11111`) ms | LOO Impact (`t_-k / t_all`) | Factorial Geomean Speedup (min–max) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    lines.append(
        f"| `00000` | Phase-1 Baseline (all OFF) | {fmt_ms(base_sec)} | 1.00× | — | — | — |"
    )
    ablation_data = []
    for idx, k in enumerate(flag_keys):
        solo_bits = ["0"] * 5
        solo_bits[idx] = "1"
        loo_bits = ["1"] * 5
        loo_bits[idx] = "0"
        solo_j = by_bits["".join(solo_bits)]
        loo_j = by_bits["".join(loo_bits)]
        solo_sp = base_sec / solo_j["median_seconds"]
        loo_imp = loo_j["median_seconds"] / full_sec
        me = effects["main_effects"][k]
        lines.append(
            f"| `{k}` | {flag_names[k]} | {fmt_ms(solo_j['median_seconds'])} | {fmt_x(solo_sp)} | "
            f"{fmt_ms(loo_j['median_seconds'])} | {fmt_x(loo_imp)} | "
            f"{fmt_x(me['geomean_speedup'])} ({fmt_x(me['min_speedup'])}–{fmt_x(me['max_speedup'])}) |"
        )
        ablation_data.append(
            {
                "factor": k,
                "solo_ms": solo_j["median_seconds"] * 1000.0,
                "solo_speedup": solo_sp,
                "loo_ms": loo_j["median_seconds"] * 1000.0,
                "loo_impact": loo_imp,
                "geomean_speedup": me["geomean_speedup"],
            }
        )
    lines.append(
        f"| `11111` | **All 5 Standard Optimizations** | **{fmt_ms(full_sec)}** | **{fmt_x(base_sec / full_sec)}** "
        f"(**{fmt_x(ref_baseline_sec / full_sec)}** vs `{ref_baseline_label}`) | — | — | — |"
    )
    lines.append("")

    # 2. Top 2-way synergy interactions
    syn_sorted = sorted(
        effects["two_way_synergy"].items(),
        key=lambda kv: abs(math.log(kv[1])),
        reverse=True,
    )
    lines.append("### Notable Two-Way Factorial Interactions (Synergy > 1.0×, Redundancy/Interference < 1.0×)")
    lines.append("")
    lines.append("| Pair | Synergy Ratio (`(t10·t01)/(t11·t00)`) | Interpretation |")
    lines.append("|---|---:|---|")
    for pair, ratio in syn_sorted[:6]:
        interp = "Strong positive synergy" if ratio > 1.15 else ("Positive synergy" if ratio > 1.03 else ("Interference / redundancy" if ratio < 0.95 else "Nearly orthogonal"))
        lines.append(f"| `{pair}` | {ratio:.3f}× | {interp} |")
    lines.append("")

    # 3. Complete 2^5 = 32 Factorial Expansion Table (sorted by median_seconds)
    lines.append(f"### Full $2^5 = 32$ Factorial Test Expansion (sorted fastest → slowest)")
    lines.append("")
    hdr_flags = " | ".join(flag_keys)
    sep_flags = " | ".join(["---:"] * len(flag_keys))
    lines.append(
        f"| Rank | Label | {hdr_flags} | Median (ms) | ms/step | Speedup vs `00000` | Speedup vs `{ref_baseline_label}` | Psi Iters | Max Err vs Jacobi Ref |"
    )
    lines.append(f"|---:|---|{sep_flags}|---:|---:|---:|---:|---:|---:|")
    ranked = sorted(jobs, key=lambda j: j["median_seconds"])
    for rank, j in enumerate(ranked, start=1):
        fl_cols = " | ".join(str(int(j["flags"][k])) for k in flag_keys)
        med = j["median_seconds"]
        lines.append(
            f"| {rank} | `{j['label']}` | {fl_cols} | {fmt_ms(med)} | {fmt_ms(j['seconds_per_step'])} | "
            f"{fmt_x(base_sec / med)} | {fmt_x(ref_baseline_sec / med)} | "
            f"{j['psi_iterations_total']} | {fmt_sci(j['max_err_vs_jacobi_ref'])} |"
        )
    lines.append("")

    return "\n".join(lines), {
        "baseline_ms": base_sec * 1000.0,
        "best_label": ranked[0]["label"],
        "best_ms": ranked[0]["median_seconds"] * 1000.0,
        "full_11111_ms": full_sec * 1000.0,
        "ablation": ablation_data,
        "effects": effects,
    }


def render_num_section(
    title: str,
    jobs: list[dict[str, Any]],
    ref_baseline_sec: float,
    ref_baseline_label: str,
    std_best_sec: float,
    std_best_label: str,
) -> tuple[str, dict[str, Any]]:
    by_key = {
        (
            j["flags"]["solver"],
            int(j["flags"]["N1_extrap"]),
            int(j["flags"]["N2_mixed_fp32"]),
            int(j["flags"]["N3_flux_fuse"]),
        ): j
        for j in jobs
    }
    p2_base = by_key[("jacobi", 0, 0, 0)]
    p2_base_sec = p2_base["median_seconds"]

    lines: list[str] = [f"## {title}", ""]

    # 1. Single-factor Ablation from Phase-2 Baseline (jacobi, e=0, m=0, f=0)
    lines.append("### One-at-a-Time Numerical Ablation (from Phase-2 Jacobi Baseline `jacobi_e0_m0_f0`)")
    lines.append("")
    lines.append(
        "| Change from `jacobi_e0_m0_f0` | Label | Median (ms) | ms/step | Speedup vs P2 Jacobi | Speedup vs `"
        + ref_baseline_label
        + "` | Psi Iters | Final Poisson Res | Err vs Exact (`psi` / max) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    ablation_cases = [
        ("Phase-2 Baseline (Jacobi FP64)", ("jacobi", 0, 0, 0)),
        ("Solver → `rbsor` (Red-Black SOR, true res≤1e-6)", ("rbsor", 0, 0, 0)),
        ("Solver → `linesor` (Y-Line RB-SOR, true res≤1e-6)", ("linesor", 0, 0, 0)),
        ("Solver → `mg` (4-level Geometric Multigrid)", ("mg", 0, 0, 0)),
        ("Solver → `dst2d` (2D Spectral DST-I Direct)", ("dst2d", 0, 0, 0)),
        ("Solver → `dst_thomas` (1D DST-I + SIMD Thomas)", ("dst_thomas", 0, 0, 0)),
        ("`N1_extrap=1` alone (on Jacobi)", ("jacobi", 1, 0, 0)),
        ("`N2_mixed_fp32=1` alone (on Jacobi)", ("jacobi", 0, 1, 0)),
        ("`N3_flux_fuse=1` alone (on Jacobi)", ("jacobi", 0, 0, 1)),
    ]
    for desc, key in ablation_cases:
        j = by_key[key]
        med = j["median_seconds"]
        psi_err = (j["metrics"].get("field_errors_exact") or j["metrics"].get("err_vs_exact_ref") or j["metrics"].get("errors_vs_exact_ref") or {}).get("psi")
        lines.append(
            f"| {desc} | `{j['label']}` | {fmt_ms(med)} | {fmt_ms(j['seconds_per_step'])} | "
            f"{fmt_x(p2_base_sec / med)} | {fmt_x(ref_baseline_sec / med)} | "
            f"{j['psi_iterations_total']} | {fmt_sci(j['final_poisson_residual'])} | "
            f"{fmt_sci(psi_err)} / {fmt_sci(j['max_err_vs_exact_ref'])} |"
        )
    lines.append("")

    # 2. Per-Solver Best Summary + Orthogonal Factor Effects per Solver
    lines.append("### Per-Solver Best Configuration & Factor Impact (`N1_extrap`, `N2_mixed_fp32`, `N3_flux_fuse`)")
    lines.append("")
    lines.append(
        "| Solver | Base `(0,0,0)` ms | Best Combo | Best ms | Best vs P2 Jacobi | Best vs `"
        + ref_baseline_label
        + "` | `N1_extrap` effect (geomean) | `N2_mixed` effect (geomean) | `N3_flux` effect (geomean) |"
    )
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    per_solver_summary = {}
    for solver in ("jacobi", "rbsor", "linesor", "mg", "dst2d", "dst_thomas"):
        sub = [j for j in jobs if j["flags"]["solver"] == solver]
        best_s = min(sub, key=lambda j: j["median_seconds"])
        base_s = by_key[(solver, 0, 0, 0)]
        eff = compute_main_and_2way_effects(sub, ["N1_extrap", "N2_mixed_fp32", "N3_flux_fuse"])
        me = eff["main_effects"]
        lines.append(
            f"| `{solver}` | {fmt_ms(base_s['median_seconds'])} | `{best_s['label']}` | "
            f"**{fmt_ms(best_s['median_seconds'])}** | {fmt_x(p2_base_sec / best_s['median_seconds'])} | "
            f"**{fmt_x(ref_baseline_sec / best_s['median_seconds'])}** | "
            f"{fmt_x(me['N1_extrap']['geomean_speedup'])} | "
            f"{fmt_x(me['N2_mixed_fp32']['geomean_speedup'])} | "
            f"{fmt_x(me['N3_flux_fuse']['geomean_speedup'])} |"
        )
        per_solver_summary[solver] = {
            "base_ms": base_s["median_seconds"] * 1000.0,
            "best_label": best_s["label"],
            "best_ms": best_s["median_seconds"] * 1000.0,
            "main_effects": {k: v["geomean_speedup"] for k, v in me.items()},
        }
    lines.append("")

    # 3. Full 48-Combination Factorial Expansion Table (sorted fastest -> slowest)
    lines.append("### Full `6 × 2 × 2 × 2 = 48` Numerical Factorial Test Expansion (sorted fastest → slowest)")
    lines.append("")
    lines.append(
        "| Rank | Label | Solver | Extrap | Mixed32 | Flux | Median (ms) | ms/step | Speedup vs P2 Jacobi | Speedup vs `"
        + ref_baseline_label
        + "` | Psi Iters | Final Poisson Res | Err vs Exact (`psi` / max) |"
    )
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    ranked = sorted(jobs, key=lambda j: j["median_seconds"])
    for rank, j in enumerate(ranked, start=1):
        fl = j["flags"]
        med = j["median_seconds"]
        psi_err = (j["metrics"].get("field_errors_exact") or j["metrics"].get("err_vs_exact_ref") or j["metrics"].get("errors_vs_exact_ref") or {}).get("psi")
        lines.append(
            f"| {rank} | `{j['label']}` | `{fl['solver']}` | {fl['N1_extrap']} | {fl['N2_mixed_fp32']} | {fl['N3_flux_fuse']} | "
            f"{fmt_ms(med)} | {fmt_ms(j['seconds_per_step'])} | {fmt_x(p2_base_sec / med)} | "
            f"{fmt_x(ref_baseline_sec / med)} | {j['psi_iterations_total']} | "
            f"{fmt_sci(j['final_poisson_residual'])} | {fmt_sci(psi_err)} / {fmt_sci(j['max_err_vs_exact_ref'])} |"
        )
    lines.append("")

    return "\n".join(lines), {
        "p2_baseline_ms": p2_base_sec * 1000.0,
        "best_label": ranked[0]["label"],
        "best_ms": ranked[0]["median_seconds"] * 1000.0,
        "speedup_vs_ref": ref_baseline_sec / ranked[0]["median_seconds"],
        "speedup_vs_std_best": std_best_sec / ranked[0]["median_seconds"],
        "per_solver": per_solver_summary,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out-md", type=Path, default=OUT_MD)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    args = parser.parse_args(argv)

    jobs = load_jobs(args.db)
    failed = [j for j in jobs if j["status"] != "completed"]
    print(f"Loaded {len(jobs)} jobs from {args.db} ({len(failed)} non-completed)")
    if failed:
        for f in failed:
            print(f"  NON-COMPLETED: id={f['id']} label={f['label']} status={f['status']} rc={f['exit_code']}")
        raise SystemExit(1)

    by_suite: dict[str, list[dict[str, Any]]] = {}
    for j in jobs:
        by_suite.setdefault(j["suite"], []).append(j)

    refs = {j["label"]: j for j in by_suite.get("reference", [])}
    f_ref = refs["F_ref_untouched"]
    p_ref_numpy = refs["P_ref_numpy"]
    p_ref_numba_4t = refs["P_ref_numba_4t"]

    f_ref_compute_sec = f_ref["median_seconds"]
    f_ref_wall_sec = (f_ref["metrics"].get("extra") or {}).get("total_wall_median_seconds", f_ref_compute_sec)
    p_ref_sec = p_ref_numpy["median_seconds"]

    md_parts = [
        "# Computational Flow Dynamics — Full Ablation & Factorial Optimization Report",
        "",
        "Generated directly from SQLite job queue database (`build/jobs.db`) after sequential (`concurrency=1`) execution on Apple M4 Max (16 cores: 12 P-cores + 4 E-cores, GCC 16.1.0, Python 3.11 + Numba 0.67 + FFTW 3.3.11).",
        "",
        "## Untouched Reference Baselines (`201×401`, 20 steps, `dt=0.001`, `tol=1e-6`, synthetic jet enabled)",
        "",
        "| Label | Language | Description | Median (ms) | ms/step | Psi Iters | Max Err vs Jacobi Ref | Max Err vs Exact PDE |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for lbl in ("F_ref_untouched", "P_ref_numpy", "P_ref_numba_default", "P_ref_numba_4t", "P_ref_jax"):
        if lbl in refs:
            j = refs[lbl]
            extra_note = ""
            if lbl == "F_ref_untouched":
                extra_note = f" (est. compute; total wall {fmt_ms(f_ref_wall_sec)} ms)"
            md_parts.append(
                f"| `{lbl}` | {j['language']} | Untouched reference{extra_note} | "
                f"{fmt_ms(j['median_seconds'])} | {fmt_ms(j['seconds_per_step'])} | "
                f"{j['psi_iterations_total']} | {fmt_sci(j['max_err_vs_jacobi_ref'])} | "
                f"{fmt_sci(j['max_err_vs_exact_ref'])} |"
            )
    md_parts.append("")

    f_std_md, f_std_stats = render_std_section(
        "Fortran Phase 1 — Standard Code Optimizations (`F1`–`F5`)",
        by_suite["fortran-std"],
        ["F1", "F2", "F3", "F4", "F5"],
        {
            "F1": "Column-major loop interchange + inline U/V + remove inner-loop minval",
            "F2": "Precomputed reciprocal tables, Jacobi RHS, and jet wall primitives",
            "F3": "Zero-copy pointer ping-pong double buffering + branchless max",
            "F4": "Hoisted race-free multi-threaded OpenMP (12T) + SIMD + atomic spin-barrier",
            "F5": "Aggressive native flags (`-O3 -mcpu=native -flto -funroll-loops -ffp-contract=fast`)",
        },
        f_ref_compute_sec,
        "F_ref_untouched",
    )

    p_std_md, p_std_stats = render_std_section(
        "Python Phase 1 — Standard Code Optimizations (`P1`–`P5`)",
        by_suite["python-std"],
        ["P1", "P2", "P3", "P4", "P5"],
        {
            "P1": "Precomputed reciprocal tables, Jacobi RHS, and jet wall lookup tables",
            "P2": "Zero-copy buffer ping-pong & preallocated scratch / in-place ufuncs",
            "P3": "Numba LLVM native JIT compilation of whole timestep loop",
            "P4": "Branchless NEON SIMD reduction + `fastmath`/`boundscheck=False` + vectorized BCs",
            "P5": "Multi-threaded execution (Numba 7T OpenMP active-wait / NumPy 4T ThreadPool)",
        },
        p_ref_sec,
        "P_ref_numpy",
    )

    f_num_md, f_num_stats = render_num_section(
        "Fortran Phase 2 — Numerical Optimizations (`6 Solvers × 2³ = 48`)",
        by_suite["fortran-num"],
        f_ref_compute_sec,
        "F_ref_untouched",
        f_std_stats["best_ms"] / 1000.0,
        f_std_stats["best_label"],
    )

    p_num_md, p_num_stats = render_num_section(
        "Python Phase 2 — Numerical Optimizations (`6 Solvers × 2³ = 48`)",
        by_suite["python-num"],
        p_ref_sec,
        "P_ref_numpy",
        p_std_stats["best_ms"] / 1000.0,
        p_std_stats["best_label"],
    )

    # Grand Progression Table
    grand_md = [
        "## Grand End-to-End Progression Summary",
        "",
        "| Stage | Fortran Winner | Fortran ms (ms/step) | Fortran Speedup | Python Winner | Python ms (ms/step) | Python Speedup (vs NumPy / vs Numba-4T) |",
        "|---|---|---:|---:|---|---:|---:|",
        f"| **0. Untouched Baseline** | `F_ref_untouched` (1T) | {fmt_ms(f_ref_compute_sec)} ({fmt_ms(f_ref_compute_sec/20)}) *(wall {fmt_ms(f_ref_wall_sec)})* | 1.00× | `P_ref_numpy` / `P_ref_numba_4t` | {fmt_ms(p_ref_sec)} / {fmt_ms(p_ref_numba_4t['median_seconds'])} | 1.00× / 1.00× |",
        f"| **1. Best Standard Code Opts** | `{f_std_stats['best_label']}` | {fmt_ms(f_std_stats['best_ms']/1000)} ({fmt_ms(f_std_stats['best_ms']/20000)}) | **{fmt_x(f_ref_compute_sec / (f_std_stats['best_ms']/1000))}** | `{p_std_stats['best_label']}` | {fmt_ms(p_std_stats['best_ms']/1000)} ({fmt_ms(p_std_stats['best_ms']/20000)}) | **{fmt_x(p_ref_sec / (p_std_stats['best_ms']/1000))}** / **{fmt_x(p_ref_numba_4t['median_seconds'] / (p_std_stats['best_ms']/1000))}** |",
        f"| **2. Best Iterative Numerical (MG)** | `{f_num_stats['per_solver']['mg']['best_label']}` | {fmt_ms(f_num_stats['per_solver']['mg']['best_ms']/1000)} ({fmt_ms(f_num_stats['per_solver']['mg']['best_ms']/20000)}) | **{fmt_x(f_ref_compute_sec / (f_num_stats['per_solver']['mg']['best_ms']/1000))}** | `{p_num_stats['per_solver']['mg']['best_label']}` | {fmt_ms(p_num_stats['per_solver']['mg']['best_ms']/1000)} ({fmt_ms(p_num_stats['per_solver']['mg']['best_ms']/20000)}) | **{fmt_x(p_ref_sec / (p_num_stats['per_solver']['mg']['best_ms']/1000))}** / **{fmt_x(p_ref_numba_4t['median_seconds'] / (p_num_stats['per_solver']['mg']['best_ms']/1000))}** |",
        f"| **3. Best Direct Spectral Numerical** | `{f_num_stats['best_label']}` | **{fmt_ms(f_num_stats['best_ms']/1000)}** (**{fmt_ms(f_num_stats['best_ms']/20000)}**) | **{fmt_x(f_ref_compute_sec / (f_num_stats['best_ms']/1000))}** *(wall **{fmt_x(f_ref_wall_sec / (f_num_stats['best_ms']/1000))}**)* | `{p_num_stats['best_label']}` | **{fmt_ms(p_num_stats['best_ms']/1000)}** (**{fmt_ms(p_num_stats['best_ms']/20000)}**) | **{fmt_x(p_ref_sec / (p_num_stats['best_ms']/1000))}** / **{fmt_x(p_ref_numba_4t['median_seconds'] / (p_num_stats['best_ms']/1000))}** |",
        "",
    ]

    full_md = "\n".join(md_parts + grand_md + [f_std_md, p_std_md, f_num_md, p_num_md])
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(full_md)

    summary_payload = {
        "total_jobs": len(jobs),
        "reference": {k: {"median_ms": v["median_seconds"] * 1000.0, "extra": v["metrics"].get("extra")} for k, v in refs.items()},
        "fortran_std": f_std_stats,
        "python_std": p_std_stats,
        "fortran_num": f_num_stats,
        "python_num": p_num_stats,
    }
    args.out_json.write_text(json.dumps(summary_payload, indent=2))
    print(f"Wrote report to {args.out_md} and JSON summary to {args.out_json}")
    print("\n".join(grand_md))


if __name__ == "__main__":
    main()

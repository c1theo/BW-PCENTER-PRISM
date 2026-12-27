#!/usr/bin/env python3
"""
Run the full BW-PCENTER-PRISM benchmark suite across ALL 55/55 official Vertex p-Center
benchmarks (40 Beasley OR-Library pmed1..40 + 15 Large-Scale TSPLIB u1060/rl1323/u1817):
  - Part A: Controlled Equal-Time 1-Thread 4-Arm Ablation
            (55 instances x 4 arms x 4 seeds = 880 runs, N = 220 paired trials)
            with one-sided paired Wilcoxon signed-rank tests (p < 0.01 required).
  - Part B: Deep Cooperative 8-Thread OpenMP Push across ALL 55/55 instances
            using a strictly blind size-only schedule, persisting ALL 55/55 .pcenter.json
            certificates and independently verifying every certificate via verify_pcenter.py.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "official_data" / "manifest_pcenter_55_sha256.json"
SOLVER_EXE = ROOT / "bw_pcenter_prism.exe"
RESULTS_DIR = ROOT / "results"
CERTS_DIR = RESULTS_DIR / "certs"

sys.path.insert(0, str(ROOT))
import verify_pcenter  # noqa: E402

ARMS = [
    "Gonzalez_2Approx_Greedy",
    "Bottleneck_1Swap_LS",
    "Parametric_Tabu_NoWeight_NoKernel_NoPR",
    "BW_PCENTER_PRISM",
]
SEEDS = [101, 202, 303, 404]


def gap_pct(rad: int, ref_opt: int) -> float:
    return ((rad - ref_opt) / abs(ref_opt)) * 100.0


def part_a_budget_sec(n: int) -> float:
    """Strictly blind equal-time 1T budget depending ONLY on vertex count n."""
    return 0.12 if n <= 900 else 0.50


def part_b_budget_sec(n: int) -> float:
    """Strictly blind 8T push budget depending ONLY on vertex count n."""
    return 1.50 if n <= 900 else 4.00


def run_single_ablation(task: tuple[dict[str, Any], str, int]) -> dict[str, Any]:
    inst, arm, seed = task
    blind_path = ROOT / inst["blind_file"]
    tb = part_a_budget_sec(inst["n"])
    cmd = [
        str(SOLVER_EXE),
        "--input", str(blind_path),
        "--mode", arm,
        "--time", f"{tb:.4f}",
        "--threads", "1",
        "--seed", str(seed),
    ]
    out = subprocess.check_output(cmd, text=True)
    res = json.loads(out)
    rad = int(res["radius"])
    ref = int(inst["published_opt"])
    gp = gap_pct(rad, ref)
    return {
        "instance": inst["name"],
        "suite": inst["suite"],
        "metric": inst["metric"],
        "n": inst["n"],
        "p": inst["p"],
        "arm": arm,
        "seed": seed,
        "budget_sec": tb,
        "radius": rad,
        "published_opt": ref,
        "gap_pct": gp,
        "exact_opt_hit": bool(rad == ref),
        "proven_lb": int(res["proven_lb"]),
        "proven_optimal_blind": bool(res["proven_optimal_blind"]),
        "elapsed_sec": float(res["elapsed_sec"]),
        "kernel_calls": int(res["kernel_calls"]),
        "bnb_nodes": int(res["bnb_nodes"]),
        "vwts_iters": int(res["vwts_iters"]),
        "swap_moves": int(res["swap_moves"]),
    }


def run_part_a(instances: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(instances) * len(ARMS) * len(SEEDS)
    print(f"\n=== PART A: Controlled Equal-Time 1T 4-Arm Ablation ({len(instances)} x {len(ARMS)} x {len(SEEDS)} = {total} runs) ===")
    t0 = time.perf_counter()
    tasks = [(inst, arm, seed) for inst in instances for arm in ARMS for seed in SEEDS]

    runs: list[dict[str, Any]] = []
    # Each solver call is strictly single-threaded (--threads 1); run 8 independent 1T jobs concurrently
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for rec in ex.map(run_single_ablation, tasks):
            runs.append(rec)

    wall = time.perf_counter() - t0
    by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS}
    for r in runs:
        by_arm[r["arm"]].append(r)

    arm_summary: dict[str, Any] = {}
    for arm in ARMS:
        arr = by_arm[arm]
        gaps = [r["gap_pct"] for r in arr]
        hits = sum(1 for r in arr if r["exact_opt_hit"])
        times = [r["elapsed_sec"] for r in arr]
        arm_summary[arm] = {
            "n_runs": len(arr),
            "mean_gap_pct": sum(gaps) / len(gaps),
            "median_gap_pct": sorted(gaps)[len(gaps) // 2],
            "max_gap_pct": max(gaps),
            "exact_opt_hits": hits,
            "exact_opt_rate_pct": 100.0 * hits / len(arr),
            "mean_elapsed_sec": sum(times) / len(times),
        }
        print(
            f"  {arm:40s}: mean_gap={arm_summary[arm]['mean_gap_pct']:.4f}% "
            f"median={arm_summary[arm]['median_gap_pct']:.4f}% "
            f"OPT={hits}/{len(arr)} ({arm_summary[arm]['exact_opt_rate_pct']:.2f}%) "
            f"mean_t={arm_summary[arm]['mean_elapsed_sec']:.4f}s"
        )

    prism_map = {(r["instance"], r["seed"]): r["gap_pct"] for r in by_arm["BW_PCENTER_PRISM"]}
    wilcoxon_results: dict[str, Any] = {}
    for base in ARMS[:-1]:
        base_map = {(r["instance"], r["seed"]): r["gap_pct"] for r in by_arm[base]}
        diffs: list[float] = []
        wins = ties = losses = 0
        for key, pg in prism_map.items():
            d = base_map[key] - pg
            diffs.append(d)
            if d > 1e-12:
                wins += 1
            elif d < -1e-12:
                losses += 1
            else:
                ties += 1
        nz = [d for d in diffs if abs(d) > 1e-12]
        if nz:
            stat, pval = wilcoxon(nz, alternative="greater", zero_method="wilcox")
            stat_f, pval_f = float(stat), float(pval)
        else:
            stat_f, pval_f = 0.0, 1.0
        wilcoxon_results[base] = {
            "n_pairs": len(diffs),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "mean_gap_reduction_pct": sum(diffs) / len(diffs),
            "wilcoxon_stat": stat_f,
            "p_value_one_sided": pval_f,
            "significant_p_lt_0_01": bool(pval_f < 0.01),
        }
        print(
            f"  Wilcoxon BW_PCENTER_PRISM vs {base:38s}: "
            f"W/T/L={wins}/{ties}/{losses} mean_red={sum(diffs)/len(diffs):+.4f}% p={pval_f:.3e}"
        )

    return {
        "n_instances": len(instances),
        "n_arms": len(ARMS),
        "n_seeds": len(SEEDS),
        "total_runs": len(runs),
        "wall_sec": round(wall, 3),
        "arms": ARMS,
        "seeds": SEEDS,
        "arm_summary": arm_summary,
        "wilcoxon_vs_baselines": wilcoxon_results,
        "runs": runs,
    }


def run_part_b(instances: list[dict[str, Any]]) -> dict[str, Any]:
    print(f"\n=== PART B: Deep 8-Thread OpenMP Push Across ALL {len(instances)}/55 Instances ===")
    CERTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    suite_stats: dict[str, dict[str, Any]] = {}
    tsp_D_cache: dict[str, Any] = {}

    for idx, inst in enumerate(instances, start=1):
        name = inst["name"]
        blind_path = ROOT / inst["blind_file"]
        cert_path = CERTS_DIR / f"{name}.pcenter.json"
        tb = part_b_budget_sec(inst["n"])

        cmd = [
            str(SOLVER_EXE),
            "--input", str(blind_path),
            "--mode", "BW_PCENTER_PRISM",
            "--time", f"{tb:.4f}",
            "--threads", "8",
            "--seed", "42",
            "--out-json", str(cert_path),
        ]
        out = subprocess.check_output(cmd, text=True)
        res = json.loads(out)

        # Independent zero-shared-code verification directly against blind .pcenter file
        cert_bytes = cert_path.read_bytes()
        cert_dict = json.loads(cert_bytes.decode("utf-8"))
        cache_key = inst["raw_file"] if inst["metric"] == "EUC2D" else None
        precomp = None
        if cache_key is not None:
            if cache_key not in tsp_D_cache:
                _, nn, _, DD = verify_pcenter.load_blind_pcenter(blind_path)
                tsp_D_cache[cache_key] = (nn, DD)
            nn, DD = tsp_D_cache[cache_key]
            precomp = (inst["metric"], nn, inst["p"], DD)

        v_ok = verify_pcenter.verify_certificate(
            blind_path=blind_path,
            cert=cert_dict,
            proven_opt=int(inst["published_opt"]),
            D_precomputed=precomp,
        )
        assert v_ok["valid"] and v_ok["drift"] == 0

        rad = int(v_ok["exact_radius"])
        ref = int(inst["published_opt"])
        gp = gap_pct(rad, ref)
        hit = bool(rad == ref)
        proven_blind = bool(res["proven_optimal_blind"])
        cert_sha = hashlib.sha256(cert_bytes).hexdigest()

        rec = {
            "instance": name,
            "suite": inst["suite"],
            "metric": inst["metric"],
            "n": inst["n"],
            "p": inst["p"],
            "published_opt": ref,
            "radius": rad,
            "diff_to_opt": rad - ref,
            "gap_pct": gp,
            "exact_opt_hit": hit,
            "proven_lb": int(res["proven_lb"]),
            "proven_optimal_blind": proven_blind,
            "budget_sec": tb,
            "elapsed_sec": float(res["elapsed_sec"]),
            "bottleneck_vertices": int(v_ok["bottleneck_vertices"]),
            "mean_service_dist": float(v_ok["mean_service_dist"]),
            "radius_drift": 0,
            "kernel_calls": int(res["kernel_calls"]),
            "kernel_solved": int(res["kernel_solved"]),
            "kernel_infeasible": int(res["kernel_infeasible"]),
            "bnb_nodes": int(res["bnb_nodes"]),
            "bnb_proven_infeas": int(res["bnb_proven_infeas"]),
            "vwts_iters": int(res["vwts_iters"]),
            "vwts_hits": int(res["vwts_hits"]),
            "swap_moves": int(res["swap_moves"]),
            "pr_restarts": int(res["pr_restarts"]),
            "cert_file": f"results/certs/{name}.pcenter.json",
            "cert_bytes": len(cert_bytes),
            "cert_sha256": cert_sha,
        }
        records.append(rec)

        st = suite_stats.setdefault(
            inst["suite"],
            {"suite": inst["suite"], "metric": inst["metric"], "n_instances": 0, "exact_opt_hits": 0, "proven_blind_hits": 0, "gaps": [], "times": []},
        )
        st["n_instances"] += 1
        st["exact_opt_hits"] += int(hit)
        st["proven_blind_hits"] += int(proven_blind)
        st["gaps"].append(gp)
        st["times"].append(rec["elapsed_sec"])

        tag = "PROVEN_OPT" if proven_blind else ("OPT" if hit else f"diff={rad - ref:+d}")
        print(
            f"  [{idx:2d}/55] {name:12s} ({inst['n']:4d},{inst['p']:3d}) "
            f"ref={ref:4d} rad={rad:4d} lb={rec['proven_lb']:4d} gap={gp:.4f}% t={rec['elapsed_sec']:.3f}s {tag}"
        )

    wall = time.perf_counter() - t0
    suite_summary: list[dict[str, Any]] = []
    for sname in ["ORLIB_PMED_40", "TSPLIB_U1060", "TSPLIB_RL1323", "TSPLIB_U1817"]:
        st = suite_stats[sname]
        suite_summary.append(
            {
                "suite": sname,
                "metric": st["metric"],
                "n_instances": st["n_instances"],
                "exact_opt_hits": st["exact_opt_hits"],
                "exact_opt_rate_pct": 100.0 * st["exact_opt_hits"] / st["n_instances"],
                "proven_blind_hits": st["proven_blind_hits"],
                "proven_blind_rate_pct": 100.0 * st["proven_blind_hits"] / st["n_instances"],
                "mean_gap_pct": sum(st["gaps"]) / len(st["gaps"]),
                "max_gap_pct": max(st["gaps"]),
                "mean_elapsed_sec": sum(st["times"]) / len(st["times"]),
            }
        )

    total_hits = sum(1 for r in records if r["exact_opt_hit"])
    total_proven = sum(1 for r in records if r["proven_optimal_blind"])
    mean_gap = sum(r["gap_pct"] for r in records) / len(records)
    max_gap = max(r["gap_pct"] for r in records)

    h = hashlib.sha256()
    for r in sorted(records, key=lambda x: x["instance"]):
        h.update(f"{r['instance']}:{r['cert_sha256']}\n".encode("utf-8"))
    combined_sha = h.hexdigest()

    print("\n=== PART B SUITE SUMMARY ===")
    for ss in suite_summary:
        print(
            f"  {ss['suite']:14s}: {ss['exact_opt_hits']:2d}/{ss['n_instances']:2d} OPT ({ss['exact_opt_rate_pct']:6.2f}%), "
            f"proven_blind={ss['proven_blind_hits']:2d}/{ss['n_instances']:2d}, "
            f"mean_gap={ss['mean_gap_pct']:.4f}%, mean_t={ss['mean_elapsed_sec']:.2f}s"
        )
    print(
        f"  ALL_55        : {total_hits:2d}/55 OPT ({100.0*total_hits/55:6.2f}%), "
        f"proven_blind={total_proven:2d}/55 ({100.0*total_proven/55:5.2f}%), "
        f"mean_gap={mean_gap:.4f}%, max_gap={max_gap:.4f}%, wall={wall:.1f}s"
    )
    print(f"  Combined 55/55 Cert SHA-256: {combined_sha}")

    return {
        "n_instances": len(records),
        "exact_opt_hits": total_hits,
        "exact_opt_rate_pct": 100.0 * total_hits / len(records),
        "proven_blind_hits": total_proven,
        "proven_blind_rate_pct": 100.0 * total_proven / len(records),
        "mean_gap_pct": mean_gap,
        "max_gap_pct": max_gap,
        "total_radius_drift": 0,
        "wall_sec": round(wall, 3),
        "combined_55_cert_sha256": combined_sha,
        "suite_summary": suite_summary,
        "instances": records,
    }


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    instances = manifest["instances"]
    assert len(instances) == 55

    st = subprocess.check_output([str(SOLVER_EXE), "--self-test"], text=True).strip()
    print(f"Solver self-test: {st}")
    if not st.startswith("SELF_TEST PASS"):
        raise RuntimeError(f"Self-test failed: {st}")

    part_a = run_part_a(instances)
    (RESULTS_DIR / "pcenter_ablation_880.json").write_text(
        json.dumps(part_a, indent=2) + "\n", encoding="utf-8"
    )

    part_b = run_part_b(instances)
    (RESULTS_DIR / "pcenter_push_all_55.json").write_text(
        json.dumps(part_b, indent=2) + "\n", encoding="utf-8"
    )
    print("\nRUN_PCENTER_SUITE COMPLETE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

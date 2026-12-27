#!/usr/bin/env python3
"""
Hostile OP-16 verification test suite for BW-PCENTER-PRISM.
Checks:
  1. Official 55/55 manifest integrity and strict blind-input isolation.
  2. Live clean-room C++20/OpenMP compilation (-Wall -Wextra -Werror) and --self-test.
  3. 12 hostile negative controls on independent verify_pcenter.py (every corruption rejected).
  4. Full 55/55 independent certificate replay + exact Part A (880 runs) and Part B JSON parity.
  5. Generic cleanroom hygiene (no em/en dashes, no hardcoded user paths, no leak patterns).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "official_data" / "manifest_pcenter_55_sha256.json"
RESULTS_DIR = ROOT / "results"
CERTS_DIR = RESULTS_DIR / "certs"
SOLVER_SRC = ROOT / "bw_pcenter_prism.cpp"

sys.path.insert(0, str(ROOT))
import verify_pcenter  # noqa: E402


def test_1_manifest_and_blind_isolation() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    instances = manifest["instances"]
    assert len(instances) == 55

    suites: dict[str, int] = {}
    for inst in instances:
        suites[inst["suite"]] = suites.get(inst["suite"], 0) + 1
        raw_path = ROOT / inst["raw_file"]
        blind_path = ROOT / inst["blind_file"]
        assert raw_path.exists()
        assert blind_path.exists()
        assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == inst["raw_sha256"]
        blind_bytes = blind_path.read_bytes()
        assert hashlib.sha256(blind_bytes).hexdigest() == inst["blind_sha256"]
        assert len(blind_bytes) == inst["blind_bytes"]

        txt = blind_bytes.decode("utf-8")
        assert "OPT" not in txt.upper()
        assert "BKS" not in txt.upper()
        first_tok = txt.split()[0]
        assert first_tok == inst["metric"]

    assert suites == {
        "ORLIB_PMED_40": 40,
        "TSPLIB_U1060": 5,
        "TSPLIB_RL1323": 5,
        "TSPLIB_U1817": 5,
    }


def test_2_live_werror_build_and_self_test(tmp_path: Path) -> None:
    out_exe = tmp_path / "bw_pcenter_prism_test.exe"
    cmd = [
        "g++", "-O3", "-march=native", "-fopenmp", "-std=c++20",
        "-Wall", "-Wextra", "-Werror",
        "-o", str(out_exe), str(SOLVER_SRC),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"C++20 -Werror build failed:\n{proc.stderr}"
    assert proc.stderr.strip() == "", f"Unexpected compiler warnings:\n{proc.stderr}"

    st = subprocess.run([str(out_exe), "--self-test"], capture_output=True, text=True, check=False)
    assert st.returncode == 0, f"Self-test failed:\n{st.stdout}\n{st.stderr}"
    assert "SELF_TEST PASS" in st.stdout
    assert "max_drift=0" in st.stdout


def test_3_hostile_negative_controls_on_verifier() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    inst = manifest["instances"][0]  # pmed1 (n=100, p=5, OPT=127)
    blind_path = ROOT / inst["blind_file"]
    cert = json.loads((CERTS_DIR / f"{inst['name']}.pcenter.json").read_text(encoding="utf-8"))
    pre = verify_pcenter.load_blind_pcenter(blind_path)

    # Valid certificate must pass
    assert verify_pcenter.verify_certificate(blind_path, cert, proven_opt=inst["published_opt"], D_precomputed=pre)["valid"]

    # Control 1: Radius drifted +1
    b1 = copy.deepcopy(cert)
    b1["radius"] += 1
    with pytest.raises(ValueError, match="drift"):
        verify_pcenter.verify_certificate(blind_path, b1, D_precomputed=pre)

    # Control 2: Radius drifted -1
    b2 = copy.deepcopy(cert)
    b2["radius"] -= 1
    with pytest.raises(ValueError, match="drift"):
        verify_pcenter.verify_certificate(blind_path, b2, D_precomputed=pre)

    # Control 3: Missing centers key
    b3 = copy.deepcopy(cert)
    del b3["centers"]
    with pytest.raises(ValueError, match="missing"):
        verify_pcenter.verify_certificate(blind_path, b3, D_precomputed=pre)

    # Control 4: Wrong center count (p - 1)
    b4 = copy.deepcopy(cert)
    b4["centers"].pop()
    with pytest.raises(ValueError, match="Center count"):
        verify_pcenter.verify_certificate(blind_path, b4, D_precomputed=pre)

    # Control 5: Duplicate center vertex
    b5 = copy.deepcopy(cert)
    b5["centers"][-1] = b5["centers"][0]
    with pytest.raises(ValueError, match="Duplicate"):
        verify_pcenter.verify_certificate(blind_path, b5, D_precomputed=pre)

    # Control 6: Negative center index
    b6 = copy.deepcopy(cert)
    b6["centers"][0] = -1
    with pytest.raises(ValueError, match="out of range"):
        verify_pcenter.verify_certificate(blind_path, b6, D_precomputed=pre)

    # Control 7: Out-of-range center index (>= n)
    b7 = copy.deepcopy(cert)
    b7["centers"][0] = inst["n"]
    with pytest.raises(ValueError, match="out of range"):
        verify_pcenter.verify_certificate(blind_path, b7, D_precomputed=pre)

    # Control 8: Boolean center index
    b8 = copy.deepcopy(cert)
    b8["centers"][0] = True
    with pytest.raises(ValueError, match="Non-integer"):
        verify_pcenter.verify_certificate(blind_path, b8, D_precomputed=pre)

    # Control 9: Float claimed radius
    b9 = copy.deepcopy(cert)
    b9["radius"] = float(b9["radius"])
    with pytest.raises(ValueError, match="exact int"):
        verify_pcenter.verify_certificate(blind_path, b9, D_precomputed=pre)

    # Control 10: Metric mismatch
    b10 = copy.deepcopy(cert)
    b10["metric"] = "EUC2D"
    with pytest.raises(ValueError, match="Metric mismatch"):
        verify_pcenter.verify_certificate(blind_path, b10, D_precomputed=pre)

    # Control 11: Impossible OPT beat
    with pytest.raises(ValueError, match="Impossible OPT beat"):
        verify_pcenter.verify_certificate(blind_path, cert, proven_opt=cert["radius"] + 1, D_precomputed=pre)

    # Control 12: Unsound proven_lb > exact_radius
    b12 = copy.deepcopy(cert)
    b12["proven_lb"] = cert["radius"] + 1
    with pytest.raises(ValueError, match="proven_lb"):
        verify_pcenter.verify_certificate(blind_path, b12, D_precomputed=pre)


def test_4_full_55_certificate_replay_and_json_parity() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    part_a = json.loads((RESULTS_DIR / "pcenter_ablation_880.json").read_text(encoding="utf-8"))
    part_b = json.loads((RESULTS_DIR / "pcenter_push_all_55.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS_DIR / "pcenter_prism_summary.json").read_text(encoding="utf-8"))

    # Part A independent replay of all 880 runs + Wilcoxon p-values
    assert part_a["total_runs"] == 880
    assert len(part_a["runs"]) == 880
    by_arm: dict[str, dict[tuple[str, int], float]] = {}
    for r in part_a["runs"]:
        by_arm.setdefault(r["arm"], {})[(r["instance"], r["seed"])] = r["gap_pct"]
    assert len(by_arm["BW_PCENTER_PRISM"]) == 220

    for base in ["Gonzalez_2Approx_Greedy", "Bottleneck_1Swap_LS", "Parametric_Tabu_NoWeight_NoKernel_NoPR"]:
        diffs = [by_arm[base][k] - by_arm["BW_PCENTER_PRISM"][k] for k in by_arm["BW_PCENTER_PRISM"]]
        nz = [d for d in diffs if abs(d) > 1e-12]
        stat, pval = wilcoxon(nz, alternative="greater", zero_method="wilcox")
        recorded = part_a["wilcoxon_vs_baselines"][base]
        assert abs(float(stat) - recorded["wilcoxon_stat"]) < 1e-9
        assert abs(float(pval) - recorded["p_value_one_sided"]) < 1e-12
        assert float(pval) < 0.01

    # Part B independent replay of ALL 55/55 .pcenter.json certificates
    assert part_b["n_instances"] == 55
    assert len(part_b["instances"]) == 55
    inst_meta = {x["name"]: x for x in manifest["instances"]}
    tsp_cache: dict[str, tuple[int, object]] = {}

    recomputed_hits = 0
    recomputed_gaps: list[float] = []
    h = hashlib.sha256()
    for rec in sorted(part_b["instances"], key=lambda x: x["instance"]):
        name = rec["instance"]
        meta = inst_meta[name]
        blind_path = ROOT / meta["blind_file"]
        cert_path = ROOT / rec["cert_file"]
        assert cert_path.exists()
        cert_bytes = cert_path.read_bytes()
        cert_sha = hashlib.sha256(cert_bytes).hexdigest()
        assert cert_sha == rec["cert_sha256"]
        assert len(cert_bytes) == rec["cert_bytes"]
        h.update(f"{name}:{cert_sha}\n".encode("utf-8"))

        precomp = None
        if meta["metric"] == "EUC2D":
            rk = meta["raw_file"]
            if rk not in tsp_cache:
                _, nn, _, DD = verify_pcenter.load_blind_pcenter(blind_path)
                tsp_cache[rk] = (nn, DD)
            nn, DD = tsp_cache[rk]
            precomp = (meta["metric"], nn, meta["p"], DD)

        cert_dict = json.loads(cert_bytes.decode("utf-8"))
        v = verify_pcenter.verify_certificate(
            blind_path=blind_path,
            cert=cert_dict,
            proven_opt=meta["published_opt"],
            D_precomputed=precomp,
        )
        assert v["valid"] and v["drift"] == 0
        assert v["exact_radius"] == rec["radius"]

        gp = (v["exact_radius"] - meta["published_opt"]) / abs(meta["published_opt"]) * 100.0
        assert abs(gp - rec["gap_pct"]) < 1e-9
        recomputed_gaps.append(gp)
        if v["exact_radius"] == meta["published_opt"]:
            recomputed_hits += 1

    assert h.hexdigest() == part_b["combined_55_cert_sha256"]
    assert recomputed_hits == part_b["exact_opt_hits"] == summary["part_b_push"]["exact_opt_hits"]
    assert recomputed_hits == 55
    assert abs((sum(recomputed_gaps) / 55.0) - part_b["mean_gap_pct"]) < 1e-9
    assert (RESULTS_DIR / "pcenter_prism_dashboard.png").stat().st_size > 50_000


def test_5_generic_cleanroom_hygiene() -> None:
    text_files = [
        ROOT / "fetch_pcenter_55.py",
        ROOT / "verify_pcenter.py",
        ROOT / "bw_pcenter_prism.cpp",
        ROOT / "run_pcenter_suite.py",
        ROOT / "generate_pcenter_report_and_plots.py",
        ROOT / "test_pcenter_op16.py",
        ROOT / "BW_PCENTER_PRISM_PAPER.md",
        RESULTS_DIR / "pcenter_prism_summary.json",
    ]
    abs_win_re = re.compile(r"[A-Za-z]:\\Users\\")
    abs_unix_re = re.compile(r"/home/[a-zA-Z0-9_.-]+/")
    secret_re = re.compile(r"(ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}|sk-[A-Za-z0-9]{20,})")

    for fp in text_files:
        assert fp.exists(), f"Missing deliverable: {fp}"
        txt = fp.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {fp.name}"
        assert "\u2013" not in txt, f"En dash found in {fp.name}"
        assert not abs_win_re.search(txt), f"Hardcoded Windows path in {fp.name}"
        assert not abs_unix_re.search(txt), f"Hardcoded Unix path in {fp.name}"
        assert not secret_re.search(txt), f"Credential-like token in {fp.name}"

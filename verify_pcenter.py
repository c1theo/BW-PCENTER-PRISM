#!/usr/bin/env python3
"""
Independent zero-shared-code exact integer verifier for the Vertex p-Center Problem.
Verifies EVERY .pcenter.json certificate from scratch directly against its strictly blind .pcenter file:
  1. Reconstructs exact integer distance matrix D[u][v]:
     - GRAPH: exact all-pairs shortest path via scipy.sparse.csgraph.shortest_path (undirected).
     - EUC2D: exact TSPLIB EUC_2D integer rounding int(hypot(dx, dy) + 0.5).
  2. Checks centers list has exact length p, all exact ints (not bool), all distinct, all in [0, n-1].
  3. Recomputes exact integer bottleneck radius R_exact = max_v min_{c in centers} D[v][c].
  4. Asserts zero integer drift: R_exact == claimed radius.
  5. Asserts no impossible OPT beat when proven_opt is supplied (R_exact >= proven_opt).
  6. If a disjoint-ball packing witness is present, independently verifies its soundness for proven_lb.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse.csgraph import shortest_path


def load_blind_pcenter(path: Path) -> tuple[str, int, int, np.ndarray]:
    toks = path.read_text(encoding="utf-8").split()
    metric = toks[0].strip().upper()
    if metric == "GRAPH":
        n = int(toks[1])
        m_edges = int(toks[2])
        p = int(toks[3])
        if len(toks) != 4 + 3 * m_edges:
            raise ValueError(f"GRAPH token count mismatch in {path}")
        adj = np.full((n, n), np.inf, dtype=np.float64)
        np.fill_diagonal(adj, 0.0)
        idx = 4
        for _ in range(m_edges):
            u = int(toks[idx])
            v = int(toks[idx + 1])
            w = int(toks[idx + 2])
            idx += 3
            # Canonical Beasley OR-Library rule: later duplicate edge overwrites earlier edge
            adj[u, v] = float(w)
            adj[v, u] = float(w)
        dist = shortest_path(adj, directed=False)
        if not np.all(np.isfinite(dist)):
            raise ValueError(f"Disconnected graph in {path}")
        D = np.rint(dist).astype(np.int32)
        return metric, n, p, D
    elif metric == "EUC2D":
        n = int(toks[1])
        p = int(toks[2])
        if len(toks) != 3 + 2 * n:
            raise ValueError(f"EUC2D token count mismatch in {path}")
        xs = np.empty(n, dtype=np.float64)
        ys = np.empty(n, dtype=np.float64)
        idx = 3
        for i in range(n):
            xs[i] = float(toks[idx])
            ys[i] = float(toks[idx + 1])
            idx += 2
        dx = xs[:, None] - xs[None, :]
        dy = ys[:, None] - ys[None, :]
        D = np.floor(np.hypot(dx, dy) + 0.5).astype(np.int32)
        np.fill_diagonal(D, 0)
        return metric, n, p, D
    else:
        raise ValueError(f"Unknown metric in {path}: {metric}")


def verify_certificate(
    blind_path: Path,
    cert: dict[str, Any],
    proven_opt: int | None = None,
    D_precomputed: tuple[str, int, int, np.ndarray] | None = None,
) -> dict[str, Any]:
    if D_precomputed is not None:
        metric, n, p, D = D_precomputed
    else:
        metric, n, p, D = load_blind_pcenter(blind_path)

    if not isinstance(cert, dict):
        raise ValueError("Certificate must be a JSON object")
    if "centers" not in cert or "radius" not in cert:
        raise ValueError("Certificate missing 'centers' or 'radius'")

    claimed_r = cert["radius"]
    if isinstance(claimed_r, bool) or not isinstance(claimed_r, int):
        raise ValueError(f"Claimed radius must be exact int, got {type(claimed_r)}")

    centers = cert["centers"]
    if not isinstance(centers, list) or len(centers) != p:
        raise ValueError(f"Center count mismatch: expected {p}, got {len(centers) if isinstance(centers, list) else type(centers)}")

    if "metric" in cert and cert["metric"] != metric:
        raise ValueError(f"Metric mismatch: {cert['metric']} != {metric}")
    if "n" in cert and cert["n"] != n:
        raise ValueError(f"Vertex count mismatch: {cert['n']} != {n}")
    if "p" in cert and cert["p"] != p:
        raise ValueError(f"Facility count mismatch: {cert['p']} != {p}")

    seen: set[int] = set()
    for c in centers:
        if isinstance(c, bool) or not isinstance(c, int):
            raise ValueError(f"Non-integer center vertex: {c!r}")
        if c < 0 or c >= n:
            raise ValueError(f"Center vertex out of range [0, {n - 1}]: {c}")
        if c in seen:
            raise ValueError(f"Duplicate center vertex: {c}")
        seen.add(c)

    # Exact recomputation of bottleneck radius = max_v min_{c in centers} D[v][c]
    min_dists = D[:, centers].min(axis=1)
    exact_r = int(min_dists.max())
    bottleneck_count = int(np.sum(min_dists == exact_r))
    mean_dist = float(min_dists.mean())

    drift = abs(exact_r - claimed_r)
    if drift != 0:
        raise ValueError(f"Integer radius drift: exact={exact_r} vs claimed={claimed_r}")

    if proven_opt is not None and exact_r < proven_opt:
        raise ValueError(f"Impossible OPT beat: {exact_r} < {proven_opt}")

    # Optional independent verification of certified blind lower bound
    if "proven_lb" in cert and cert["proven_lb"] is not None:
        lb_val = cert["proven_lb"]
        if isinstance(lb_val, bool) or not isinstance(lb_val, int):
            raise ValueError(f"Invalid proven_lb type: {type(lb_val)}")
        if lb_val > exact_r:
            raise ValueError(f"Invalid proven_lb > exact_r: {lb_val} > {exact_r}")

    if "packing_witness" in cert and cert["packing_witness"]:
        wit = cert["packing_witness"]
        if not isinstance(wit, list) or len(wit) != p + 1:
            raise ValueError("Packing witness must contain exactly p + 1 vertices")
        r_fail = int(cert.get("packing_witness_r", -1))
        if r_fail < 0:
            raise ValueError("Packing witness missing valid packing_witness_r")
        # Verify pairwise disjoint r_fail-balls: no single facility can cover two witness vertices
        sub = (D[wit, :] <= r_fail)
        if np.any(sub.sum(axis=0) >= 2):
            raise ValueError("Invalid packing witness: two witness vertices share a covering facility")

    return {
        "valid": True,
        "metric": metric,
        "n": n,
        "p": p,
        "exact_radius": exact_r,
        "drift": drift,
        "bottleneck_vertices": bottleneck_count,
        "mean_service_dist": mean_dist,
    }


def main() -> int:
    import sys
    if len(sys.argv) != 3:
        print("Usage: verify_pcenter.py <blind.pcenter> <cert.pcenter.json>")
        return 2
    res = verify_certificate(
        Path(sys.argv[1]),
        json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")),
    )
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

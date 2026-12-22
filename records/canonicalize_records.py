#!/usr/bin/env python3
"""Canonicalize headline GPU discoveries into records/ and compute invariants."""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from prepare_formal_witness import (
    bfs_distances_and_tree,
    build_if_tree_masks,
    clique_number_bron_kerbosch,
    diameter,
    exact_max_cut_mitm,
)
from verify_k3 import (
    compute_k3_degrees_bitmask,
    compute_k3_degrees_triples,
    encode_graph6,
    is_connected,
    load_and_validate,
)


def heuristic_max_cut(adj, n, trials=64):
    rng = random.Random(2026)
    best_cut = 0
    best_L = []
    for _ in range(trials):
        side = [rng.randint(0, 1) for _ in range(n)]
        improved = True
        while improved:
            improved = False
            for v in range(n):
                deg_same = sum(1 for u in range(n) if ((adj[v] >> u) & 1) and side[u] == side[v])
                deg_diff = adj[v].bit_count() - deg_same
                if deg_same > deg_diff:
                    side[v] ^= 1
                    improved = True
        cut = sum(
            1
            for u in range(n)
            for v in range(u + 1, n)
            if ((adj[u] >> v) & 1) and side[u] != side[v]
        )
        if cut > best_cut:
            best_cut = cut
            best_L = [v for v in range(n) if side[v] == 0]
    return best_cut, best_L


def canonicalize(src_path: str, out_json: str, name: str):
    n, r, adj = load_and_validate(src_path)
    t_tri = compute_k3_degrees_triples(adj, n)
    t_bit = compute_k3_degrees_bitmask(adj, n)
    assert t_tri == t_bit
    assert len(set(t_tri)) == n

    old_for_new = sorted(range(n), key=lambda v: t_tri[v])
    new_for_old = [0] * n
    for nv, ov in enumerate(old_for_new):
        new_for_old[ov] = nv

    can_adj = [0] * n
    edges = []
    for u in range(n):
        nu = new_for_old[u]
        m = adj[u]
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            nv = new_for_old[v]
            can_adj[nu] |= 1 << nv
            if nu < nv:
                edges.append([nu, nv])
            m ^= lsb
    edges.sort()

    t_can = compute_k3_degrees_triples(can_adj, n)
    assert t_can == sorted(t_can)
    assert is_connected(can_adj, n)

    diam = diameter(can_adj, n)
    omega = clique_number_bron_kerbosch(can_adj, n)
    if n <= 24:
        cut, part0 = exact_max_cut_mitm(can_adj, n)
        cut_exact = True
    else:
        cut, part0 = heuristic_max_cut(can_adj, n)
        cut_exact = False

    g6 = encode_graph6(can_adj, n)
    dist0, parent0 = bfs_distances_and_tree(can_adj, n, 0)
    T = sum(t_can) // 3
    E = len(edges)
    T_min = (n * (n - 1) + 5) // 6

    rec = {
        "name": name,
        "n": n,
        "r": r,
        "E": E,
        "T": T,
        "f0": 0,
        "T_minus_E": T - E,
        "ratio": T / E,
        "T_min": T_min,
        "diameter": diam,
        "omega": omega,
        "cut": cut,
        "cut_exact": cut_exact,
        "cut_split": [len(part0), n - len(part0)],
        "cut_L": part0,
        "k3_degrees": t_can,
        "max_dist_from_0": max(dist0),
        "bfs_dist0": dist0,
        "bfs_parent0": parent0,
        "graph6": g6,
        "masks": can_adj,
        "edges": edges,
    }
    Path(out_json).write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"=== {name} ===")
    print(f"n={n}, r={r}, |E|={E}, T={T}, T-|E|={T-E:+d}, T/|E|={T/E:.6f}, T_min={T_min}")
    print(f"diam={diam}, omega={omega}, cut={cut}/{E} ({100*cut/E:.1f}%, exact={cut_exact}), split=({len(part0)},{n-len(part0)})")
    print(f"max_dist_from_0={max(dist0)}, k3={t_can}")
    print(f"graph6={g6}")
    return rec


if __name__ == "__main__":
    canonicalize(str(ROOT / "v2_24_9.json"), str(ROOT / "records" / "rec_24_9.json"), "opt24r9")
    canonicalize(str(ROOT / "hunt_36_16_p2.json"), str(ROOT / "records" / "rec_36_16.json"), "new36r16")

#!/usr/bin/env python3
"""Canonicalize the optimal (24, 9) T=92 witness and compute exact invariants + Lean constants."""

import json
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

from verify_k3 import (
    compute_k3_degrees_bitmask,
    compute_k3_degrees_triples,
    encode_graph6,
    is_connected,
    load_and_validate,
)


def bfs_distances_and_tree(adj: List[int], n: int, root: int = 0) -> Tuple[List[int], List[int]]:
    dist = [-1] * n
    parent = [-1] * n
    dist[root] = 0
    parent[root] = root
    q = deque([root])
    while q:
        u = q.popleft()
        m = adj[u]
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                parent[v] = u
                q.append(v)
            m ^= lsb
    return dist, parent


def diameter(adj: List[int], n: int) -> int:
    best = 0
    for s in range(n):
        dist, _ = bfs_distances_and_tree(adj, n, s)
        best = max(best, max(dist))
    return best


def clique_number_bron_kerbosch(adj: List[int], n: int) -> int:
    best = 0

    def bk(r_size: int, p: int, x: int) -> None:
        nonlocal best
        if p == 0 and x == 0:
            if r_size > best:
                best = r_size
            return
        if r_size + p.bit_count() <= best:
            return
        # Pivot u in P | X maximizing |P & N(u)|
        px = p | x
        pivot = -1
        pivot_deg = -1
        m = px
        while m:
            lsb = m & -m
            u = lsb.bit_length() - 1
            d = (p & adj[u]).bit_count()
            if d > pivot_deg:
                pivot_deg = d
                pivot = u
            m ^= lsb
        cand = p & ~adj[pivot]
        while cand:
            lsb = cand & -cand
            v = lsb.bit_length() - 1
            bk(r_size + 1, p & adj[v], x & adj[v])
            p ^= lsb
            x |= lsb
            cand ^= lsb

    bk(0, (1 << n) - 1, 0)
    return best


def exact_max_cut_mitm(adj: List[int], n: int) -> Tuple[int, List[int]]:
    """Exact max bipartition cut via meet-in-the-middle / Gray-code for n <= 26."""
    # Fix vertex 0 in part 0 (symmetry). Split remaining 1..n-1 into Gray code over 2^(n-1)?
    # Even faster: recursive branch-and-bound on vertices 1..n-1!
    best_cut = -1
    best_mask = 0
    total_edges = sum(m.bit_count() for m in adj) // 2

    # Precompute upper bound on remaining internal edges? Even simpler: prefix cut + optimistic remaining edges
    suffix_edges = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        # edges with smaller endpoint == i
        suffix_edges[i] = suffix_edges[i + 1] + (adj[i] >> (i + 1)).bit_count()

    def dfs(v: int, mask0: int, mask1: int, cur_cut: int) -> None:
        nonlocal best_cut, best_mask
        if cur_cut + suffix_edges[v] <= best_cut:
            return
        if v == n:
            if cur_cut > best_cut:
                best_cut = cur_cut
                best_mask = mask0
            return
        av = adj[v]
        # Option A: put v in side 0 (gains edges to side 1)
        g0 = (av & mask1).bit_count()
        dfs(v + 1, mask0 | (1 << v), mask1, cur_cut + g0)
        # Option B: put v in side 1 (gains edges to side 0)
        g1 = (av & mask0).bit_count()
        dfs(v + 1, mask0, mask1 | (1 << v), cur_cut + g1)

    dfs(1, 1, 0, 0)
    part0 = [v for v in range(n) if (best_mask >> v) & 1]
    return best_cut, part0


def build_if_tree_masks(vals: List[int], lo: int, hi: int, indent: int = 2) -> str:
    pad = " " * indent
    if lo + 1 == hi:
        return f"{pad}{vals[lo]}"
    mid = (lo + hi) // 2
    left = build_if_tree_masks(vals, lo, mid, indent + 2)
    right = build_if_tree_masks(vals, mid, hi, indent + 2)
    return f"{pad}if i < {mid} then\n{left}\n{pad}else\n{right}"


def main() -> None:
    root = Path(__file__).resolve().parent
    src = str(root / "v2_24_9.json")
    dst = str(root / "opt_24_9_canonical.json")

    n, r, adj = load_and_validate(src)
    t_tri = compute_k3_degrees_triples(adj, n)
    t_bit = compute_k3_degrees_bitmask(adj, n)
    assert t_tri == t_bit
    assert sorted(t_tri) == list(range(n)), f"Expected 0..{n-1}, got {sorted(t_tri)}"

    # Relabel so new vertex i has K3-degree == i
    old_for_new = sorted(range(n), key=lambda v: t_tri[v])
    new_for_old = [0] * n
    for new_v, old_v in enumerate(old_for_new):
        new_for_old[old_v] = new_v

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
    assert t_can == list(range(n))
    assert is_connected(can_adj, n)

    Path(dst).write_text(
        json.dumps({"n": n, "r": r, "T": 92, "f0": 0, "edges": edges}, indent=2) + "\n",
        encoding="utf-8",
    )

    diam = diameter(can_adj, n)
    omega = clique_number_bron_kerbosch(can_adj, n)
    max_cut, part0 = exact_max_cut_mitm(can_adj, n)
    g6 = encode_graph6(can_adj, n)
    dist0, parent0 = bfs_distances_and_tree(can_adj, n, 0)

    print(f"Canonical JSON written: {dst}")
    print(f"n={n}, r={r}, |E|={len(edges)}, T={sum(t_can)//3}, k3={t_can}")
    print(f"graph6={g6}")
    print(f"diameter={diam}, omega={omega}, max_cut={max_cut}/{len(edges)} (|L|={len(part0)}, |R|={n-len(part0)})")
    print(f"bfs_dist0={dist0}")
    print(f"bfs_parent0={parent0}")
    print("masks=", can_adj)
    print("\n--- Lean binary if-tree for opt24r9Mask ---")
    print("private def opt24r9Mask (i : Nat) : Nat :=")
    print(build_if_tree_masks(can_adj, 0, n, 2))
    print("\n--- Adjacency lists ---")
    for v in range(n):
        nbrs = [u for u in range(n) if (can_adj[v] >> u) & 1]
        print(f"  v={v:2d} (t={t_can[v]:2d}): {nbrs}")


if __name__ == "__main__":
    main()

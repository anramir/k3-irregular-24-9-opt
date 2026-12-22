#!/usr/bin/env python3
"""Independent exact verifier ("El Árbitro") for regular K3-irregular graphs."""

import argparse
import json
import sys
from collections import Counter, deque
from pathlib import Path
from typing import List, Tuple


def encode_graph6(adj: List[int], n: int) -> str:
    """Encode a simple graph (n <= 62) in McKay graph6 format."""
    if not (0 <= n <= 62):
        raise ValueError("graph6 encoder here supports n <= 62")
    out = [chr(63 + n)]
    bits = []
    for j in range(1, n):
        for i in range(j):
            bits.append((adj[i] >> j) & 1)
    while len(bits) % 6 != 0:
        bits.append(0)
    for idx in range(0, len(bits), 6):
        val = 0
        for b in range(6):
            val = (val << 1) | bits[idx + b]
        out.append(chr(63 + val))
    return "".join(out)


def load_and_validate(path: str) -> Tuple[int, int, List[int]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    n = int(data["n"])
    r = int(data["r"])
    if n <= 0 or r < 0 or r >= n or (n * r) % 2 != 0:
        raise ValueError(f"Invalid (n, r) = ({n}, {r})")

    adj = [0] * n
    seen = set()
    for edge in data["edges"]:
        u, v = int(edge[0]), int(edge[1])
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"Vertex out of range: ({u}, {v})")
        if u == v:
            raise ValueError(f"Self-loop at {u}")
        key = (u, v) if u < v else (v, u)
        if key in seen:
            raise ValueError(f"Duplicate edge {key}")
        seen.add(key)
        adj[u] |= 1 << v
        adj[v] |= 1 << u

    for v in range(n):
        deg = adj[v].bit_count()
        if deg != r:
            raise ValueError(f"Not {r}-regular: deg({v}) = {deg}")

    return n, r, adj


def compute_k3_degrees_triples(adj: List[int], n: int) -> List[int]:
    """Independent O(n^3) triple enumeration."""
    t = [0] * n
    for i in range(n):
        ai = adj[i]
        for j in range(i + 1, n):
            if not ((ai >> j) & 1):
                continue
            common = ai & adj[j]
            # Count k > j in common
            m = common >> (j + 1)
            while m:
                lsb = m & -m
                k = (j + 1) + (lsb.bit_length() - 1)
                t[i] += 1
                t[j] += 1
                t[k] += 1
                m ^= lsb
    return t


def compute_k3_degrees_bitmask(adj: List[int], n: int) -> List[int]:
    """Independent bitmask common-neighbor counting."""
    t = [0] * n
    for v in range(n):
        s = 0
        m = adj[v]
        while m:
            lsb = m & -m
            u = lsb.bit_length() - 1
            s += (adj[v] & adj[u]).bit_count()
            m ^= lsb
        assert s % 2 == 0
        t[v] = s // 2
    return t


def is_connected(adj: List[int], n: int) -> bool:
    if n <= 1:
        return True
    visited = 1
    q = deque([0])
    while q:
        u = q.popleft()
        unvisited_nbrs = adj[u] & ~visited
        while unvisited_nbrs:
            lsb = unvisited_nbrs & -unvisited_nbrs
            v = lsb.bit_length() - 1
            visited |= lsb
            q.append(v)
            unvisited_nbrs ^= lsb
    return visited == (1 << n) - 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent verifier for regular K3-irregular graphs")
    parser.add_argument("graph", help="Path to graph JSON file")
    args = parser.parse_args()

    n, r, adj = load_and_validate(args.graph)
    t_tri = compute_k3_degrees_triples(adj, n)
    t_bit = compute_k3_degrees_bitmask(adj, n)
    if t_tri != t_bit:
        print("INTERNAL ERROR: triple enumeration != bitmask counting!", file=sys.stderr)
        return 2

    sum_t = sum(t_tri)
    assert sum_t % 3 == 0
    T = sum_t // 3
    E = (n * r) // 2
    counts = Counter(t_tri)
    f0 = sum(c * (c - 1) // 2 for c in counts.values())
    distinct = len(counts)
    conn = is_connected(adj, n)
    g6 = encode_graph6(adj, n) if n <= 62 else "N/A"
    t_sorted = sorted(t_tri)

    status = "PASS" if f0 == 0 else "FAIL"
    print(
        f"{status} (n={n}, r={r}): |E|={E}, T={T}, T-|E|={T - E:+d}, "
        f"T/|E|={T / E:.6f}, distinct={distinct}/{n}, f0={f0}, "
        f"connected={conn}, k3_range=[{t_sorted[0]}..{t_sorted[-1]}]"
    )
    print(f"k3_degrees_sorted={t_sorted}")
    print(f"graph6={g6}")
    return 0 if f0 == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

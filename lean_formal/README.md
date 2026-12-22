# Formal Verification of the Optimal `(24, 9)` $K_3$-Irregular Graph ($T = 92$)

This standalone Lean 4 project (`leanprover/lean4:v4.34.1`, zero external dependencies) formally proves the exact minimum triangle count among all $9$-regular $K_3$-irregular graphs of order $24$ (Open Problem 3 of Bernardo Quintero's [*Regular $K_3$-irregular graphs with fewer triangles than edges, and a 9-regular example of order 22*](https://airr.science/papers/ARR-2026-4VAZYHXK6791B9TF/), AIRR record `ARR-2026-4VAZYHXK6791B9TF`):

$$\min_{G \in \mathcal{R}(24,9)} T(G) = 92.$$

## Verified Invariants

- **Order / Regularity / Edges:** $n = 24$, $r = 9$, $|E| = 108$
- **Triangles:** $T(G) = 92$ ($T - |E| = -16$, $T/|E| = 23/27 \approx 0.851852$)
- **$K_3$-degrees:** $t(v) = v \in \{0, 1, \dots, 23\}$ (pairwise distinct; triangle-free vertex $v = 0$)
- **Connectivity / Diameter / Clique / Max Cut:** connected, $\mathrm{diam}(G) = 3$, $\omega(G) = 6$, $\mathrm{maxcut}(G) = 82/108$ ($|L|=14, |R|=10$)
- **Canonical `graph6`:**
  ```text
  WFzf?z`gV?BqoOFK[?gsbWTKEY?WNoGzsIiCCi`GbSH_\Of
  ```

## Adjacency Lists (`v : t(v) | neighbors`)

| $v$ | $t(v)$ | Neighbors | $v$ | $t(v)$ | Neighbors |
|---:|---:|---|---:|---:|---|
| 0 | 0 | 3, 4, 5, 6, 8, 9, 10, 12, 14 | 12 | 12 | 0, 1, 7, 17, 18, 20, 21, 22, 23 |
| 1 | 1 | 3, 4, 5, 6, 8, 10, 12, 14, 16 | 13 | 13 | 3, 4, 5, 8, 9, 14, 15, 18, 19 |
| 2 | 2 | 3, 4, 5, 6, 8, 9, 10, 14, 16 | 14 | 14 | 0, 1, 2, 11, 13, 15, 16, 18, 19 |
| 3 | 3 | 0, 1, 2, 7, 11, 13, 15, 21, 22 | 15 | 15 | 3, 4, 6, 9, 13, 14, 16, 18, 19 |
| 4 | 4 | 0, 1, 2, 7, 11, 13, 15, 18, 20 | 16 | 16 | 1, 2, 7, 9, 11, 14, 15, 18, 19 |
| 5 | 5 | 0, 1, 2, 7, 11, 13, 17, 18, 19 | 17 | 17 | 5, 6, 9, 10, 12, 20, 21, 22, 23 |
| 6 | 6 | 0, 1, 2, 11, 15, 17, 20, 21, 23 | 18 | 18 | 4, 5, 11, 12, 13, 14, 15, 16, 19 |
| 7 | 7 | 3, 4, 5, 8, 9, 12, 16, 22, 23 | 19 | 19 | 5, 9, 10, 11, 13, 14, 15, 16, 18 |
| 8 | 8 | 0, 1, 2, 7, 13, 20, 21, 22, 23 | 20 | 20 | 4, 6, 8, 10, 12, 17, 21, 22, 23 |
| 9 | 9 | 0, 2, 7, 11, 13, 15, 16, 17, 19 | 21 | 21 | 3, 6, 8, 10, 12, 17, 20, 22, 23 |
| 10 | 10 | 0, 1, 2, 17, 19, 20, 21, 22, 23 | 22 | 22 | 3, 7, 8, 10, 12, 17, 20, 21, 23 |
| 11 | 11 | 3, 4, 5, 6, 9, 14, 16, 18, 19 | 23 | 23 | 6, 7, 8, 10, 12, 17, 20, 21, 22 |

## Lean 4 Verification & Axiom Audit

Built with `lake build --wfail` (`Lean 4.34.1`, zero `sorry`, zero `admit`, zero `native_decide`):

```text
info: Opt24r9.lean:610:0: 'Opt24r9.opt24r9_exact_minimum' depends on axioms: [propext, Classical.choice, Quot.sound]
info: Opt24r9.lean:611:0: 'Opt24r9.universal_lower_bound_24' depends on axioms: [propext, Classical.choice, Quot.sound]
Build completed successfully (3 jobs).
```

Also cross-checked with [verify_k3.py](../verify_k3.py) on [opt_24_9_canonical.json](../opt_24_9_canonical.json) and verified via kernel mutation checks (`T = 92 -> 91` and `≥ 92 -> ≥ 93` both rejected).

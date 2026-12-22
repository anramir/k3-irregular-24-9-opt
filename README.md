# Exact Minimum Triangles in 9-Regular $K_3$-Irregular Graphs of Order 24 and a New 16-Regular Example of Order 36

Preprint, CUDA Parallel Tempering solver, independent Python verifier, and pure-kernel Lean 4 proofs (`0 sorry`, `0 native_decide`, standard axioms only) addressing Open Problem 3 of Bernardo Quintero's [*Regular $K_3$-irregular graphs with fewer triangles than edges, and a 9-regular example of order 22*](https://airr.science/papers/ARR-2026-4VAZYHXK6791B9TF/) (AIRR record `ARR-2026-4VAZYHXK6791B9TF`, [`king-tero/regular-k3-irregular-graphs`](https://github.com/king-tero/regular-k3-irregular-graphs)).

**Author:** Andrés Ramírez Martín (`@anramir`), Independent Researcher.

---

## Headline Results

1. **Exact Minimum for `(24, 9)` (`G*_{24,9}`):**
   - $n = 24$, $r = 9$, $|E| = 108$, **$T = 92$** ($T - |E| = -16$, $T/|E| = 23/27 \approx 0.851852$), $\mathrm{diam} = 3$, $\omega = 6$, exact max cut $82/108$.
   - $K_3$-degrees $t(v) = v \in \{0, 1, \dots, 23\}$ (matching the universal distinctness floor $T_{\min} = \lceil 24 \cdot 23 / 6 \rceil = 92$, improving $T = 100$ by 8 triangles).
   - Canonical `graph6`: `WFzf?z`gV?BqoOFK[?gsbWTKEY?WNoGzsIiCCi`GbSH_\Of`

2. **New Counterexample `(36, 16)` (`G_{36,16}`):**
   - $n = 36$, $r = 16$, $|E| = 288$, **$T = 254$** ($T - |E| = -34$, $T/|E| = 127/144 \approx 0.881944$), $\mathrm{diam} = 3$, $\omega = 4$, cut $258/288$.
   - Canonical `graph6`: `c?B~vrw}Fo^?}?{?^?Fo?@~~w?GN}no?Fg?A@\]o?O_~kN@}tQ@t|G?}}t?M^bS@~hIGCnthGNdaOlo@K]cAnjj@?Nv[Sro?ryT?Jgktx`

---

## Repository Contents

- [`paper.pdf`](paper.pdf) & [`paper.tex`](paper.tex): Preprint with theorems, adjacency lists, [`figures/ratio_comparison.png`](figures/ratio_comparison.png), Parallel Tempering methodology, limitations, and pure-kernel Lean 4 verification audit.
- `lean_formal/`: Zero-dependency pure Lean 4 (`v4.34.1`) proofs (`Opt24r9.lean`, `AllRecords.lean`, `lakefile.toml`, `lean-toolchain`), zero `sorry`, zero `native_decide`, standard axioms only (`lake build --wfail`).
- `solver_k3_gpu_v2.cu` & `solver_k3_gpu.cu`: CUDA Parallel Tempering + host polish solvers (`sm_121`).
- `verify_k3.py`, `records/`, `seeds/`: Independent stdlib-only verifier and canonicalized witness JSONs.

---

## Reproduce & Verify

```bash
# 1. Independent Python verification
python3 verify_k3.py records/rec_24_9.json
python3 verify_k3.py records/rec_36_16.json

# 2. Pure-kernel Lean 4 formal proofs
cd lean_formal && lake build --wfail

# 3. Compile manuscript with Tectonic (0 warnings, 0 overfull/underfull)
tectonic -X compile --keep-logs paper.tex

# 4. Build CUDA GPU solver
nvcc -O3 -arch=sm_121 -std=c++17 solver_k3_gpu_v2.cu -o solver_k3_gpu_v2
./solver_k3_gpu_v2 --test
```

---

## AI Assistance Disclosure

AI-assisted tooling (Antigravity) supported search orchestration, drafting of the CUDA Parallel Tempering solver and Lean 4 formalizations, verification automation, and manuscript editing. Every graph witness was independently verified by exact Python arithmetic and formally proved inside the pure Lean 4 proof kernel using standard axioms only. **Andrés Ramírez Martín** directed, reviewed, verified, and assumes full responsibility for this work and its released artifacts.

---

## License

- **Source code** (`*.cu`, `*.py`): [Apache License 2.0](LICENSE).
- **Manuscript, figures, and graph witnesses** (`paper.tex`, `paper.pdf`, `figures/`, `records/`, `*.json`): [CC BY 4.0](LICENSE-DATA-CC-BY-4.0.txt).

---

## Citation

```bibtex
@misc{ramirezmartin2026k3opt,
  author       = {Ram{\'i}rez Mart{\'i}n, Andr{\'e}s},
  title        = {Exact Minimum Triangles in 9-Regular $K_3$-Irregular Graphs of Order 24 and a New 16-Regular Example of Order 36},
  year         = {2026},
  howpublished = {\url{https://github.com/anramir/k3-irregular-24-9-opt}}
}
```

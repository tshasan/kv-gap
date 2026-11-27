# AGENTS.md — Working Guide for `kv-gap`

This repository formalizes sharp theorems about KV-cache eviction and certified log-biased key-merging in Transformer attention, paired with real-world LLM verification and an interactive browser demo.

Follow these rules on every task so the repository stays as clean, audited, and reproducible as `centroid-gap`.

---

## 1. Repository Layout

Keep the top level minimal and predictable:

| Path | Purpose |
|---|---|
| `KvGap.lean`, `KvGap/` | Lean 4 proofs (one cohesive topic per module) |
| `checks/` | `AuditAxioms.lean` + exact-arithmetic Python witness replay scripts |
| `experiments/` | Reproducible LLM benchmarks (CLI scripts, saved JSON/CSV summaries) |
| `demo/index.html` | Single-file, zero-dependency interactive browser demo |
| `paper/` | LaTeX source (`main.tex`, `refs.bib`) and compiled PDF |
| `PROMPTS.md` | Task prompts for each research milestone |
| `README.md` | Concise summary synced strictly to verified theorems & measurements |

Do **not** commit scratch notebooks, temporary logs, model weights, `.lake/`, or `.venv/`.

---

## 2. Lean 4 Verification Bar (Non-Negotiable)

- **Zero `sorry`, zero `admit`, zero custom `axiom`s.**
- Only the three standard Lean axioms are permitted: `propext`, `Classical.choice`, `Quot.sound`.
- Every new module under `KvGap/` must be imported in `KvGap.lean`.
- Every headline theorem cited in `README.md` or `paper/main.tex` **must** be added to `expectedTheorems` in `checks/AuditAxioms.lean` so renaming or deleting it breaks CI/audits immediately.
- Before finishing any Lean task, you **must** run and pass both:
  ```sh
  lake build
  lake env lean checks/AuditAxioms.lean
  ```
- Keep theorem statements clean and faithful to the mathematical claim—never weaken hypotheses silently or smuggle vacuous assumptions (`False`, empty types, unattained bounds).
- For every explicit counterexample / witness family (eviction trap, sharpness witness, naive merging gap, orthogonal floor), also add a small exact-arithmetic / high-precision Python replay check in `checks/` that independently verifies the numbers.

---

## 3. Empirical & Scientific Honesty Bar

- **Separate validation and test splits.** If a hyperparameter or threshold is tuned, tune it on validation only. If any exploratory log ever touches test numbers, document that caveat explicitly (just like `centroid-gap`).
- **Report uncertainty.** Include bootstrap 95% confidence intervals (or exact counts over all trials/heads) rather than cherry-picked single examples.
- **Distinguish ceilings from methods.** Never present an oracle bound as an achievable online algorithm.
- **Verify the theorem on real activations.** For the LLM benchmark, explicitly check the fraction of layers/heads where empirical attention error obeys `TV_empirical ≤ tanh(R * ρ / 2)` (up to float32 rounding).
- Every script in `experiments/` must be runnable from a single documented CLI command with fixed random seeds and write machine-readable results (`json`/`csv`).

---

## 4. Interactive Demo Bar (`demo/index.html`)

- Must be a **single self-contained HTML file** (inline CSS + JS, zero external CDN dependencies) that works by opening `demo/index.html` directly in a browser or hosting on GitHub Pages.
- Must visually demonstrate the exact mathematical phenomenon proved in Lean:
  1. Show the failure live (Heavy-Hitter eviction dropping the needle / naive merging distorting attention).
  2. One-click toggle to the fix (Log-biased key merging with `+log(m)`).
  3. Live numeric readout of `TV` vs. the certified `tanh(R * ρ / 2)` ceiling that updates as the user drags the query or adjusts `R` and `ρ`.
- Keep the UI crisp, legible, and mobile-friendly—no clutter or bloated frameworks.

---

## 5. Documentation & Commit Hygiene

- **Never claim an unverified result in `README.md` or `paper/main.tex`.** Every theorem listed in `README.md` must exist in `checks/AuditAxioms.lean`; every empirical number must come from a committed result file or reproducible script.
- Keep `README.md` short, concrete, and scannable (results, demo link, exact verification commands, layout).
- Make focused, atomic commits: one logical milestone per commit (e.g., `feat(lean): prove sharp tanh(delta/2) merging bound`, `feat(demo): add interactive kv-gap visualizer`).
- Never leave broken builds or failing checks on `main`.

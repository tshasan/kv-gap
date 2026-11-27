# AGENTS.md

Rules for agents working in `kv-gap`. Keep the repository small, plain, and verifiable.

## Layout

- `KvGap.lean`, `KvGap/` — Lean 4 proofs, one topic per file.
- `checks/` — `AuditAxioms.lean` and Python scripts that replay constructed witnesses.
- `experiments/` — Reproducible LLM scripts and saved JSON/CSV outputs.
- `demo/index.html` — Single-file, dependency-free HTML demo.
- `paper/` — LaTeX source (`main.tex`, `refs.bib`) and PDF.

Do not commit scratch files, notebooks, logs, model weights, `.lake/`, or `.venv/`.

## Lean proofs

- No `sorry`, `admit`, custom `axiom`, or `native_decide`. Only `propext`, `Classical.choice`, and `Quot.sound` are allowed.
- Search Mathlib first (`lean-lsp` MCP or `.agents/skills/prover-scout/scripts/scout.py loogle`) before writing helper lemmas.
- Check hypotheses are satisfiable before proving. Replay concrete witnesses in Python under `checks/`.
- Import every new module in `KvGap.lean` and add every headline theorem to `expectedTheorems` in `checks/AuditAxioms.lean`.
- Run and pass both before finishing:
  ```sh
  lake build
  lake env lean checks/AuditAxioms.lean
  ```
  Or run the full Nix verification, which uses all cores by default:
  ```sh
  nix run .#verify
  nix flake check
  ```

## Experiments and writing

- Keep validation and test splits separate. If any choice ever saw test results, state that caveat plainly.
- Use the Nix apps for resource-heavy runs: `nix run .#bench`, `nix run .#replay -- ... --workers $(nproc)`, and `nix run .#collect` for GPU collection. Do not commit `.venv`, raw attention tensors, or model weights.
- Report 95% bootstrap confidence intervals or exact counts across trials/heads.
- Distinguish oracle ceilings from online methods.
- Check prior art (`scout.py arxiv` / `s2`) before claiming novelty; cite related work accurately.
- Keep `README.md` and `paper/main.tex` plain, concise, and hype-free. Only state results that exist in the repo and pass checks.
- Make small, focused commits; never leave a broken build on `main`.

---
name: prover-scout
description: Search Mathlib lemmas via Loogle and check mathematical/ML prior art on arXiv and Semantic Scholar. Use before proving a new theorem or helper lemma so we never reinvent existing Mathlib lemmas or reprove already-published results without citing them.
---

# Prover Scout

Use `scripts/scout.py` (relative to this skill directory) before designing a new theorem or writing non-trivial helper lemmas.

## 1. Search Mathlib before writing helper lemmas

```sh
python3 .agents/skills/prover-scout/scripts/scout.py loogle "Real.tanh" -n 10
python3 .agents/skills/prover-scout/scripts/scout.py loogle "inner, norm, mul" -n 10
```

Prefer existing Mathlib lemmas over re-proving basic algebra, analysis, or finite-set identities. If `lean-lsp` MCP is connected, you can also use its local/Loogle search tools directly.

## 2. Check prior art before claiming novelty

Before finalizing a theorem statement or paper claim, search arXiv and Semantic Scholar:

```sh
python3 .agents/skills/prover-scout/scripts/scout.py arxiv 'all:"KV cache" AND all:merging' -n 8
python3 .agents/skills/prover-scout/scripts/scout.py s2 "KV cache merging attention bound" -n 8
```

When a related result exists:
- Record the arXiv ID / title for `paper/refs.bib`.
- Explicitly note how our theorem differs (e.g. sharper constant, exact attainment witness, formal verification in Lean 4, or weaker assumptions).

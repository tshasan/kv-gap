---
name: prover-scout
description: Search Mathlib lemmas via Loogle and check prior art on arXiv and Semantic Scholar. Use before proving helper lemmas or claiming novelty.
---

# Prover scout

Run `scripts/scout.py` before writing non-trivial helper lemmas or finalizing theorem claims.

Mathlib (Loogle):
```sh
python3 .agents/skills/prover-scout/scripts/scout.py loogle "Real.tanh, Real.exp" -n 10
```

Prior art (arXiv / Semantic Scholar):
```sh
python3 .agents/skills/prover-scout/scripts/scout.py arxiv 'all:"KV cache" AND all:merging' -n 8
python3 .agents/skills/prover-scout/scripts/scout.py s2 "KV cache merging attention bound" -n 8
```

Record relevant papers in `paper/refs.bib` and note how our theorem differs.

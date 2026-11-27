---
name: lean-prover
description: Lean 4 proving workflow for kv-gap. Use when writing, debugging, or auditing proofs in KvGap/.
---

# Lean prover workflow

1. Search Mathlib first (`lean-lsp` MCP or `.agents/skills/prover-scout/scripts/scout.py loogle`) before writing helper lemmas.
2. Check that theorem hypotheses are satisfiable before proving. Replay concrete witnesses in Python under `checks/`.
3. Check edits incrementally with `lean-lsp` or `lake env lean <file>`.
4. Never use `sorry`, `admit`, custom `axiom`, or `native_decide`. Only `propext`, `Classical.choice`, and `Quot.sound` are allowed.
5. Before finishing: import new modules in `KvGap.lean`, add headline theorems to `expectedTheorems` in `checks/AuditAxioms.lean`, and run `lake build && lake env lean checks/AuditAxioms.lean`.

---
name: lean-prover
description: Rigorous Lean 4 theorem proving workflow for kv-gap. Use whenever writing, editing, debugging, or auditing Lean 4 proofs in KvGap/.
---

# Rigorous Lean 4 Prover Workflow

Follow this exact discipline for every proof in `KvGap/`:

## 1. Search First, Prove Second
- Before writing a helper lemma, search Mathlib using `lean-lsp` MCP (if connected) or the `prover-scout` skill (`loogle`).
- Check exact Mathlib v4.24.0 signatures so you don't waste turns guessing names.

## 2. Anti-Vacuity & Statement Audit
- Before spending time proving a theorem, check that its hypotheses are **simultaneously satisfiable** (no hidden `False`, no empty `Fin 0`, no contradictory inequalities).
- For every counterexample or sharpness witness, verify the exact numbers in Python first (`checks/check_*.py`) before formalizing in Lean.

## 3. Clean Incremental Proof Loop
- Decompose complex proofs into small, reusable helper lemmas with explicit types.
- Use `lean-lsp` goal inspection or `lake env lean <file>` for fast feedback instead of rebuilding the whole project after every edit.
- **Forbidden:** `sorry`, `admit`, custom `axiom`s, and `native_decide` (which introduces `Lean.ofReduceBool`).
- Only standard axioms are allowed: `propext`, `Classical.choice`, `Quot.sound`.

## 4. Mandatory Exit Gate
Before marking any Lean task complete:
1. Import the new module in `KvGap.lean`.
2. Add every headline theorem name to `expectedTheorems` in `checks/AuditAxioms.lean`.
3. Run and pass:
   ```sh
   lake build
   lake env lean checks/AuditAxioms.lean
   ```
4. If the theorem has a concrete witness or bound, add/run its Python replay script in `checks/`.

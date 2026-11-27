# kv-gap

Lean 4 proofs about KV-cache compression in attention: what cumulative-attention eviction can drop, what key merging loses without a count bias, and what one scalar bias per merged slot guarantees.

## Planned results

All results will be proved in Lean 4 with only standard axioms (`propext`, `Classical.choice`, `Quot.sound`). Worst-case constructions are not typical behavior.

- **Eviction blindspot (`KvGap/EvictionTrap.lean`).** A cumulative-attention eviction rule can drop a key that carries more than $1 - \varepsilon$ of the next query's exact softmax weight.
- **Log-biased merging bound (`KvGap/MergingBound.lean`).** Merging each cluster of radius $\rho$ into one key with scalar bias $\log |C_c|$ keeps total-variation error at most $\tanh(R\rho/2)$ for every query of norm at most $R$. The bound is attained.
- **Unbiased merging gap (`KvGap/EvictionTrap.lean`).** Even at radius $\rho = 0$ (duplicate keys), omitting $\log |C_c|$ gives TV error $\frac{(m-1)e^\Delta}{(m+e^\Delta)(1+e^\Delta)}$, approaching $1$ as $m \to \infty$; adding $\log m$ gives $0$.
- **Orthogonal floor (`KvGap/OrthogonalFloor.lean`).** On $B+1$ orthonormal keys, any $B$-slot eviction rule has TV error at least $\frac{e^R}{e^R + B}$ on some query of norm $R$, and any $B$-slot partition has covering radius at least $1/\sqrt{2}$.

## Check the proofs

Lean and Mathlib are pinned at `v4.24.0`. With [elan](https://github.com/leanprover/elan) or `nix develop`:

```sh
lake exe cache get
lake build
lake env lean checks/AuditAxioms.lean
```

## Layout

| Path | Contents |
|---|---|
| `KvGap/`, `KvGap.lean` | Lean 4 proofs |
| `checks/` | Axiom audit and Python witness checks |
| `experiments/` | LLM measurements |
| `demo/` | Single-file HTML demo |
| `paper/` | LaTeX source and PDF |
| `AGENTS.md` | Rules for agents working in this repo |
| `PROMPTS.md` | Task prompts by milestone |

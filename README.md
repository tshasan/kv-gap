# kv-gap

Lean 4 proofs about KV-cache compression in Transformer attention: why heavy-hitter eviction drops critical tokens, why naive key merging distorts softmax, and how one scalar log-count bias per slot yields a sharp, query-agnostic guarantee.

## Planned Results

All proofs will be formalized in Lean 4 with zero `sorry` and audited against standard axioms (`propext`, `Classical.choice`, `Quot.sound`):

- **Heavy-hitter eviction blindspot (`KvGap/EvictionTrap.lean`).** Any cumulative-attention eviction policy (H2O / Scissorhands) can be forced to evict a unique key carrying $> 1 - \varepsilon$ of the next query's exact softmax attention.
- **Sharp log-biased merging bound (`KvGap/MergingBound.lean`).** Merging each cluster of radius $\rho$ into one key plus one scalar bias $\log |C_c|$ guarantees $\mathrm{TV}(\alpha_{\text{full}}, \hat{\alpha}) \le \tanh(R\rho/2)$ for every future query of norm $\le R$. The constant $\tanh(R\rho/2)$ is attained exactly.
- **Zero-radius failure of naive merging (`KvGap/EvictionTrap.lean`).** Even at $\rho = 0$ (exact duplicate keys), dropping the $\log |C_c|$ bias causes exact TV error $\frac{(m-1)e^\Delta}{(m+e^\Delta)(1+e^\Delta)}$, approaching $1$ as $m \to \infty$; adding $\log m$ drops the error to $0$.
- **Orthogonal-key floor (`KvGap/OrthogonalFloor.lean`).** On $B+1$ mutually orthonormal keys, any $B$-slot eviction policy suffers $\mathrm{TV} \ge \frac{e^R}{e^R + B}$ and any $B$-slot partition has covering radius $\ge 1/\sqrt{2}$.

## Check the proofs

Lean and Mathlib are pinned at `v4.24.0`. With [elan](https://github.com/leanprover/elan), or `nix develop`:

```sh
lake exe cache get
lake build
lake env lean checks/AuditAxioms.lean
```

## Layout

| Path | Contents |
|---|---|
| `KvGap/`, `KvGap.lean` | Lean 4 proofs |
| `checks/` | Axiom audit and exact-arithmetic witness replays |
| `experiments/` | Real-world LLM benchmarks |
| `demo/` | Interactive single-file HTML demo |
| `paper/` | LaTeX source and PDF |
| `AGENTS.md` | Engineering, proof, and honesty standards for agents |
| `PROMPTS.md` | Modular task prompts to drive the research |

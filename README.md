# kv-gap

Lean 4 proofs and reference measurements about KV-cache compression in attention: what cumulative-attention eviction can drop, what key merging loses without a count bias, and what one scalar bias per merged slot guarantees.

## Formal results

Proved in Lean 4 with only the standard axioms (`propext`, `Classical.choice`, `Quot.sound`). The audit covers 82 theorem declarations. Worst-case constructions are not typical behavior.

- **Eviction blindspot (`KvGap/EvictionTrap.lean`).** A cumulative-attention eviction rule can drop a key that carries more than $1-\varepsilon$ of the next query's exact softmax weight.
- **Log-biased merging bound (`KvGap/MergingBound.lean`).** Merging each cluster of radius $\rho$ into one key with scalar bias $\log|C_c|$ keeps the cluster-mass total-variation error at most $\tanh(R\rho/2)$ for every query of norm at most $R$. The underlying softmax bound is sharp; the two-cluster construction that attains it is in `paper/main.tex`.
- **Output bound (`KvGap/MergingBound.lean`).** With $\|v_i-vBar_{assign(i)}\|\le\rho_v$ and centered representatives $\|vBar_c-v_0\|\le M$, the attention-output error is at most $2M\tanh(R\rho/2)+\rho_v$. The original-value norm hypothesis is not needed; the theorem is shift-invariant.
- **Unbiased merging gap (`KvGap/EvictionTrap.lean`).** At radius $\rho=0$ (duplicate keys), omitting $\log|C_c|$ gives TV error $\frac{(m-1)e^\Delta}{(m+e^\Delta)(1+e^\Delta)}$. For fixed $\Delta$ this tends to $\frac{e^\Delta}{1+e^\Delta}$; the worst case over $\Delta$ is $\frac{\sqrt m-1}{\sqrt m+1}$ at $\Delta=\log\sqrt m$, which tends to $1$. Adding $\log m$ gives $0$.
- **Orthogonal floor (`KvGap/OrthogonalFloor.lean`).** On $B+1$ orthonormal keys, any fixed $B$-slot retained set has TV error at least $\frac{e^R}{e^R+B}$ on some query of norm $R$, and any $B$-slot partition has covering radius at least $1/\sqrt2$. The floor is for query-independent decisions; an oracle that sees the query can avoid the chosen query.

## Check the proofs

Lean and Mathlib are pinned at `v4.24.0`. With [elan](https://github.com/leanprover/elan) or `nix develop`:

```sh
lake exe cache get
lake build
lake env lean checks/AuditAxioms.lean
python3 checks/check_merging_bound.py
python3 checks/check_eviction_trap.py
python3 checks/check_certified_kv.py
python3 checks/check_bench_certified_kv.py
python3 checks/check_replay_metrics.py
```

The audit currently reports 82 theorem declarations, all with only the standard axioms.

## Certified reference implementation

`experiments/certified_kv.py` is a dependency-free implementation of the verified bounds. It keeps cluster counts and radii, adds `log|C|` before softmax, reports the TV/output certificate, and can fall back to exact attention.

```sh
python3 experiments/certified_kv.py
```

The core API is `compress`, `compress_to_target`, `Certificate`, `answer`, `answer_partial`, and `allocate_slots`. Two details matter for the measured numbers:

- `value_mode="exact"` keeps the merged weights but uses exact within-cluster conditional values. This isolates the value-error contribution and gives the tighter output bound.
- `answer_partial` fetches the largest-radius clusters first. This is a greedy per-cluster fallback, not an optimal allocator.

The cache still stores the full cold keys and values for fallback, so the reference implementation **does not measure a memory saving**. It measures the error and the fetch fraction of the certified decision layer.

## Synthetic benchmark

```sh
python3 experiments/bench_certified_kv.py
```

The fixed-seed run is written to `experiments/results/bench_certified_kv.json`. It is a mechanism check, not a real-model result. `evict_tv` is token-level; `bias_tv`/`nobias_tv` are cluster-level, so compare output errors rather than the TV columns across methods.

| Scenario | Slots | $\rho$ | No-bias TV | Bias TV | Evict out | Bias out | Exact-value out | Global fallback | Partial fetch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clustered | 16 | 0.777 | 0.1375 | **0.0157** | 1.2816 | 0.2663 | **0.0192** | 1.00 | 1.00 |
| duplicates | 8 | 0 | ~0 | ~0 | 1.2746 | 0 | 0 | 0 | 0 |
| duplicate gap | 2 | 0 | 0.1679 | **0** | 1.7883 | 0 | 0 | 0 | 0 |
| orthonormal | 12 | 0.986 | 0.7267 | **0.0945** | 2.5879 | 1.0997 | **0.3521** | 1.00 | 0.08 |
| eviction trap | 2 | 0 | 0.0925 | **0** | 1.8012 | 0 | 0 | 0 | 0 |

Observations:

- The count bias is the dominant correction when cluster sizes are unequal (7–9× lower TV above). It cancels when every cluster has the same size.
- The global max-radius certificate is 20–50× looser than the realized error on clustered keys. At target 0.5 it falls back 100%. At target 0.9 the clustered fallback drops to 34%; at 0.99 to 0%. In other words, avoiding fallback requires a nearly vacuous guarantee.
- The value term dominates the output bound. Mean-merged values give an 8.3 output bound on clustered keys versus 0.27 actual; exact values reduce the actual error to 0.019 and the bound to 3.3. The value radius is the bottleneck, not the key radius.
- Per-cluster fallback helps when a few clusters are bad (orthonormal fetches 8% and becomes exact) but not when every cluster is similarly loose (clustered fetches 100%).

## Real-model replay (smoke test)

`experiments/collect_attention.py` collects per-head queries, keys, values, and attention from GPT-2-style models (GPT-2 has no RoPE, so `c_attn` exposes the exact q/k/v). `experiments/replay_metrics.py` replays cumulative-attention eviction, observation-window eviction, oracle eviction, merging with/without the bias, key-only merging, and certified/partial fallback.

```sh
# One-time local environment; .venv is ignored by git.
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python transformers

.venv/bin/python experiments/collect_attention.py \
  --model gpt2 --num-prompts 3 --max-tokens 256 \
  --max-layers 2 --max-heads 4 --n-query 8

.venv/bin/python experiments/replay_metrics.py \
  --input experiments/results/attention/gpt2 \
  --output experiments/results/replay_gpt2_smoke.json \
  --csv experiments/results/replay_gpt2_smoke.csv \
  --budgets 0.15,0.25 --targets 0.1,0.2,0.5
```

The committed smoke run covers **3 prompts, 210–225 tokens, 2 layers × 4 heads, 8 queries per head, GPT-2 on CPU**. It is not the full 50-prompt × 512–2048-token evaluation. Means are over 192 records per method per budget; the JSON contains 95% bootstrap CIs.

| Budget 15% | TV | Output error |
|---|---:|---:|
| Cumulative eviction | 0.5514 [0.511, 0.593] | 0.7749 |
| Window eviction | 0.4576 [0.418, 0.497] | 0.6302 |
| Oracle eviction | 0.2076 [0.177, 0.236] | 0.2630 |
| Merge, no bias | 0.3499 [0.320, 0.382] | 0.8214 |
| Merge, `log |C|` | **0.1317 [0.107, 0.162]** | 0.5664 |
| Merge, `log |C|`, exact values | 0.1317 | **0.2400** |

| Budget 25% | TV | Output error |
|---|---:|---:|
| Cumulative eviction | 0.4641 [0.424, 0.505] | 0.6031 |
| Window eviction | 0.3720 [0.328, 0.417] | 0.4712 |
| Oracle eviction | 0.1333 [0.111, 0.155] | 0.1458 |
| Merge, no bias | 0.3405 [0.311, 0.370] | 0.7681 |
| Merge, `log |C|` | **0.1209 [0.100, 0.145]** | 0.4348 |
| Merge, `log |C|`, exact values | 0.1209 | **0.2391** |

Measured $\rho$ is large on GPT-2 keys (6.26 at 15%, 5.54 at 25%), with mean effective query norm $R=1.31$. The global certificate therefore has TV bound 0.97/0.96 and falls back **100%** at targets 0.1, 0.2, and 0.5. Partial fallback reduces the fetched cluster fraction to 0.87–0.88 (15%) and 0.73–0.76 (25%), with realized TV/error near zero; it does not reach the useful <50% fetch regime.

No certificate violations were observed on the certified or biased-merge paths across 4,608 records. The no-bias path violates the biased certificate 16/192 times per budget, as expected.

## Status

The formal core is established: the count bias is necessary, the `tanh(R\rho/2)` bound is sharp, and the eviction/orthogonal floors are crisp worst-case statements. The synthetic and GPT-2 smoke measurements show the bias is practically significant (2.6–2.8× lower TV than no-bias) and that key-only merging is competitive with oracle eviction on output error.

The runtime certificate is not yet useful enough: on real GPT-2 keys the global radius bound is too loose, and even partial fallback fetches 73–100% of clusters at the tested budgets. The P0 gate is therefore **partially passed**: the bias and no-violation conditions pass, the fallback-rate condition fails. The next decisive work is a tighter certificate (per-cluster/empirical or sketch-based), not more Lean.

## Prior art

The closest work found in a November 2026 scan is KeepKV (`arXiv:2504.09936`, merge counts plus zero-perturbation merging), SelKV (`arXiv:2607.16213`, attention-ratio compensation), CORE (`arXiv:2610.02235`, mass-preserving writes and a four-term certificate), Error Certificates for KV-Cache Eviction (`arXiv:2607.21475`, deterministic certificates and randomized design), VerKV (`arXiv:2611.11319`), VeriCache (`arXiv:2605.17613`), KVMerger (`arXiv:2407.08454`), and Compactor (`arXiv:2507.08143`). The log-count correction is related to existing attention-compensation mechanisms; the formal sharp bound and adversarial floors are the distinct part. See `paper/refs.bib` and `paper/related_work.md`.

## Layout

| Path | Contents |
|---|---|
| `KvGap/`, `KvGap.lean` | Lean 4 proofs |
| `checks/` | Axiom audit and Python witness/replay checks |
| `experiments/` | Certified KV reference implementation and GPT-2 replay |
| `experiments/results/` | Committed JSON/CSV summaries; raw attention tensors are ignored |
| `demo/` | Single-file HTML demo |
| `paper/` | LaTeX source, refs, related-work table |
| `AGENTS.md` | Rules for agents working in this repo |
| `PROMPTS.md` | Task prompts by milestone |

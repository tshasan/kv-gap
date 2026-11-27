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

Lean and Mathlib are pinned at `v4.24.0`. The shortest path is the Nix flake:

```sh
nix run .#verify      # Lean build + axiom audit + all Python checks
nix flake check       # sandboxed Python witness checks
```

`nix run .#verify` sets `LEAN_NUM_THREADS=$(nproc)` and uses all cores for the Lean build. Lean verification is an app rather than a sandboxed flake check because `lake exe cache get` needs the Mathlib cache/network.

Manual equivalent:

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

## Nix

The flake provides a default dev shell with elan, Python+numpy, uv, tectonic, and nixfmt; it exports `LEAN_NUM_THREADS=$(nproc)` and, on NixOS with an NVIDIA driver, the host `libcuda.so.1` path so CUDA wheels work without a wrapper.

```sh
nix develop                 # Lean + Python + paper + formatter
nix develop .#ml            # minimal ML shell (uv, Python+numpy, build tools)
nix run .#verify            # Lean build, audit, Python checks
nix run .#bench             # synthetic benchmark
nix run .#replay -- --input experiments/results/attention/gpt2_512/gpt2 --workers 12
nix run .#collect -- --model gpt2 --num-prompts 10 --max-tokens 512 --device cuda
nix run .#paper             # build paper/main.pdf
nix run .#demo              # serve demo/index.html on :8000
```

Resource defaults: `verify` uses all cores through `LEAN_NUM_THREADS`; `replay` defaults to `--workers $(nproc)` and honors `WORKERS`; GPU replay (`--device cuda`) forces one worker and uses the local `.venv` CUDA torch. For the small per-head replay tensors, CPU multiprocessing is faster than GPU launch overhead; the GPU is used for collection and for larger/batched runs. Set `PORT` to change the demo port.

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

## Real-model replay (10-prompt validation)

`experiments/collect_attention.py` collects per-head queries, keys, values, and attention from GPT-2-style models (GPT-2 has no RoPE, so `c_attn` exposes the exact q/k/v). `experiments/replay_metrics.py` replays cumulative-attention eviction, observation-window eviction, oracle eviction, merging with/without the bias, key-only merging, and certified/partial fallback.

The collector uses the GPU; the replay uses CPU multiprocessing because the per-head tensors are small and thousands of tiny GPU kernels are launch-bound. The optional `--device cuda` replay path matches the CPU output exactly.

```sh
# One-time local environment; .venv is ignored by git.
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu130 torch
uv pip install --python .venv/bin/python transformers

# NixOS: put the host driver's libcuda.so.1 on LD_LIBRARY_PATH.
experiments/gpu_env.sh .venv/bin/python experiments/collect_attention.py \
  --model gpt2 --num-prompts 10 --max-tokens 512 \
  --max-layers 2 --max-heads 4 --n-query 8 --device cuda \
  --output-dir experiments/results/attention/gpt2_512

.venv/bin/python experiments/replay_metrics.py \
  --input experiments/results/attention/gpt2_512/gpt2 \
  --output experiments/results/replay_gpt2_512.json \
  --csv experiments/results/replay_gpt2_512.csv \
  --budgets 0.15,0.25 --targets 0.1,0.2,0.5 --workers 12
```

The committed validation covers **10 prompts, 512 tokens, 2 layers × 4 heads, 8 queries per head, GPT-2**. It is not the full 50-prompt × 512–2048-token, all-layer/all-head evaluation. Means are over 7,680 records per method per budget; the JSON contains 95% bootstrap CIs. The 10×512 run took about 20 minutes with 12 CPU workers; collection on the RTX 4070 SUPER took under a minute.

| Budget 15% | TV | Output error |
|---|---:|---:|
| Cumulative eviction | 0.4690 [0.447, 0.492] | 0.5257 [0.490, 0.564] |
| Window eviction | 0.3636 [0.340, 0.388] | 0.4026 [0.366, 0.438] |
| Oracle eviction | 0.1325 [0.122, 0.143] | 0.0986 [0.088, 0.109] |
| Merge, no bias | 0.2682 [0.254, 0.283] | 0.7199 [0.683, 0.754] |
| Merge, `log |C|` | **0.1007 [0.090, 0.111]** | 0.5174 [0.485, 0.549] |
| Merge, `log |C|`, exact values | 0.1007 [0.091, 0.111] | **0.1849 [0.167, 0.203]** |

| Budget 25% | TV | Output error |
|---|---:|---:|
| Cumulative eviction | 0.3915 [0.366, 0.416] | 0.4742 [0.437, 0.512] |
| Window eviction | 0.2821 [0.260, 0.305] | 0.3319 [0.301, 0.366] |
| Oracle eviction | 0.0626 [0.058, 0.068] | 0.0475 [0.043, 0.053] |
| Merge, no bias | 0.2909 [0.275, 0.304] | 0.6721 [0.640, 0.705] |
| Merge, `log |C|` | **0.1139 [0.103, 0.125]** | 0.4260 [0.397, 0.456] |
| Merge, `log |C|`, exact values | 0.1139 [0.103, 0.126] | **0.2114 [0.193, 0.229]** |

Measured $\rho$ is large on GPT-2 keys (5.81 at 15%, 5.03 at 25%), with mean effective query norm $R=1.416$. The global certificate therefore has TV bound 0.981/0.975 and falls back **100%** at targets 0.1, 0.2, and 0.5. Partial fallback reduces the fetched cluster fraction to 0.89 (15%) and 0.75 (25%), with realized TV/error near zero; it does not reach the useful <50% fetch regime.

No certificate violations were observed on the certified or biased-merge paths across 15,360 records. The no-bias path is not covered by the biased certificate; in this run it happened to stay below the very loose bound. The key-only merge beats the online eviction methods on output error, but the oracle eviction is better, especially at 25% (0.048 vs 0.211).

## Status

The formal core is established: the count bias is necessary, the `tanh(R\rho/2)` bound is sharp, and the eviction/orthogonal floors are crisp worst-case statements. The GPT-2 validation shows the bias is practically significant (2.55–2.66× lower TV than no bias) and that key-only merging beats online eviction on output error, though not the query-aware oracle.

The runtime certificate is not yet useful enough: on real GPT-2 keys the global radius bound is too loose, and even partial fallback fetches 75–89% of clusters at the tested budgets. The P0 gate is therefore **partially passed**: the bias and no-violation conditions pass; the fallback-rate condition fails. The next decisive work is a tighter certificate (per-cluster/empirical or sketch-based), not more Lean.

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
| `flake.nix`, `flake.lock` | Nix dev shells, checks, and apps |
| `AGENTS.md` | Rules for agents working in this repo |
| `PROMPTS.md` | Task prompts by milestone |

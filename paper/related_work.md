# Related work

This table is based on abstracts plus the KeepKV Appendix A.4 section; it is a working map, not a full close reading. Update it after reading the papers in full.

| Work | Mechanism / assumption | What it guarantees | Relation to kv-gap |
|---|---|---|---|
| H2O (`2306.14048`) | Keep heavy hitters by cumulative attention; recent-window heuristic. | Empirical generation quality at a KV budget; no worst-case query guarantee. | The eviction-trap construction shows a prefix-heavy key can become the next query's dominant key and be dropped. |
| SnapKV (`2404.14469`) | Score keys with an observation window; query-agnostic compression. | Empirical long-context quality. | The replay includes an observation-window proxy; the trap is not specific to SnapKV. |
| StreamingLLM (`2309.17453`) | Keep attention sinks plus a recent window. | Stable streaming with a bounded cache. | Different failure mode; sinks and recency can avoid some eviction traps. |
| TOVA (`2401.06104`) | Keep the top attention states at each step (multi-state RNN view). | Empirical quality; no geometric certificate. | Baseline in the full comparison; not implemented in the smoke replay. |
| PyramidKV (`2406.02069`) | Layer-wise pyramidal budget allocation. | Empirical quality at a fixed total budget. | The `allocate_slots` reference allocator is a much simpler certificate-driven alternative. |
| KVMerger (`2407.08454`) | Merge similar keys with Gaussian-kernel weights. | Empirical long-context quality. | The zero-radius gap shows why a count/mass correction matters when cluster sizes are unequal. |
| KeepKV (`2504.09936`) | Electoral Votes records merge counts; ZIP-Merging adjusts weights; multi-step error bound. | Zero current-step output perturbation; multi-step upper bound. | Closest to the `log|C|` correction. kv-gap contributes a formal TV bound in terms of a geometric radius and sharp worst-case constructions. |
| SelKV (`2607.16213`) | Attention-ratio compensation via a decoding-time logit bias from prefill statistics. | Empirical quality, especially GQA models. | The log-count bias is a query-independent special case of attention compensation. |
| CORE (`2610.02235`) | Exact eviction-error factorization; mass-preserving writes; four-term pre-compensation certificate. | Per-step error certificate and calibrated retention. | Closest to the mass-correction/certificate framing; CORE is broader and empirical, kv-gap is a formal worst-case analysis of the merging term. |
| Error Certificates (`2607.21475`) | Poisson sampling with known inclusion probabilities; deterministic impossibility result. | Identifiable per-step eviction error under randomization; no consistent deterministic self-certificate. | Explains why a deterministic radius/count bound must be conservative. kv-gap's certificate is a valid upper bound, not an estimator of realized error. |
| VerKV (`2611.11319`) | Pivotal tokens + token-level sketch + CPU-resident full cache; `(ε, δ)` attention guarantee; fetch on failure. | Bounded attention error with a controlled fetch rate. | The `answer`/`answer_partial` fallback architecture is a deterministic analogue; VerKV's sketch is the tighter alternative. |
| VeriCache (`2605.17613`) | Draft with compressed KV, verify against full KV. | Identical output to full-cache decoding. | System-level verification; kv-gap does not implement a serving path. |
| Compactor (`2507.08143`) | Approximate leverage scores; query-agnostic compression. | Empirical quality at 20% retention. | A strong query-agnostic eviction baseline for P4. |
| Behavior-Preserving (`2610.06479`) | Score evictions by KL to the full-cache next-token distribution. | Empirical behavior preservation. | A different target (predictive behavior) than the attention-TV certificate. |

## Novelty boundary

The count/mass correction itself is not new: KeepKV's Electoral Votes, SelKV's attention-ratio compensation, and CORE's mass-preserving writes all address attention sag. The distinct part of kv-gap is:

1. a machine-checked, sharp `tanh(Rρ/2)` TV bound for log-biased merging;
2. a machine-checked eviction blindspot and orthogonal floor that separate online from oracle decisions;
3. a reference measurement showing the count bias is practically significant, and that the value radius (not the key radius) is the output-certificate bottleneck.

The paper should not claim a new practical compression method or a new certificate architecture without a full baseline comparison.

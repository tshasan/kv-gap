# Related work

This table is based on abstracts plus the KeepKV Appendix A.4 section; it is a working map, not a full close reading. Update it after reading the papers in full.

| Work | Mechanism / assumption | What it guarantees | Relation to taugap |
|---|---|---|---|
| H2O (`2306.14048`) | Keep heavy hitters by cumulative attention; recent-window heuristic. | Empirical generation quality at a KV budget; no worst-case query guarantee. | The eviction-trap construction shows a prefix-heavy key can become the next query's dominant key and be dropped. |
| SnapKV (`2404.14469`) | Score keys with an observation window; query-agnostic compression. | Empirical long-context quality. | The replay includes an observation-window proxy; the trap is not specific to SnapKV. |
| StreamingLLM (`2309.17453`) | Keep attention sinks plus a recent window. | Stable streaming with a bounded cache. | Different failure mode; sinks and recency can avoid some eviction traps. |
| TOVA (`2401.06104`) | Keep the top attention states at each step (multi-state RNN view). | Empirical quality; no geometric certificate. | Baseline in the full comparison; not implemented in the smoke replay. |
| PyramidKV (`2406.02069`) | Layer-wise pyramidal budget allocation. | Empirical quality at a fixed total budget. | The `allocate_slots` reference allocator is a much simpler certificate-driven alternative. |
| Quest (`2406.10774`, ICML 2024) | Page-level coordinate-wise min/max key bounds; query-aware fixed top-$k$ page fetch. | Empirical long-context quality and latency; no worst-case error guarantee at a given $k$. | The same block/page-fetch structure. taugap adds a certificate/stopping view and compares fixed top-$k$ with patience and a per-query oracle at equal output error. |
| InfLLM (`2402.04617`, NeurIPS 2024) | Block-level representative-key memory with fixed top-$k$ blocks, attention sinks, and a local window. | Training-free long-context extrapolation; empirical. | A fixed-$k$ block-fetch baseline. Its local window is analogous to the recent reserve, but neither gives a per-query error certificate. |
| RetrievalAttention (`2409.10516`, NeurIPS 2025) | ANNS/vector retrieval inside attention; builds the index from prefill queries and identifies the query--key OOD gap via Mahalanobis distance. | Empirical long-context speed/accuracy; no deterministic per-query error bound. | Supports the query-distribution-shift concern behind held-out query splits. Centroid routing is the analytic $\tau\to0$ limit, not an ANNS system. |
| Twilight (`2502.02770`, NeurIPS 2025) | Hierarchical top-$p$ adaptive pruning on top of sparse attention (e.g. Quest), with 4-bit quantized keys and sorting-free binary search. | Adaptive token budgets and empirical speed/accuracy; top-$p$ is statistical, not a worst-case certificate. | Fixed top-$k$ is the baseline our certificate/patience work targets. Twilight is the adaptive-budget alternative; taugap does not claim adaptive sparsity as new. |
| KVMerger (`2407.08454`) | Merge similar keys with Gaussian-kernel weights. | Empirical long-context quality. | The zero-radius gap shows why a count/mass correction matters when cluster sizes are unequal. |
| KeepKV (`2504.09936`) | Electoral Votes records merge counts; ZIP-Merging adjusts weights; multi-step error bound. | Zero current-step output perturbation; multi-step upper bound. | Closest to the `log|C|` correction. taugap contributes a formal TV bound in terms of a geometric radius and sharp worst-case constructions. |
| SelKV (`2607.16213`) | Attention-ratio compensation via a decoding-time logit bias from prefill statistics. | Empirical quality, especially GQA models. | The log-count bias is a query-independent special case of attention compensation. |
| CORE (`2610.02235`) | Exact eviction-error factorization; mass-preserving writes; four-term pre-compensation certificate. | Per-step error certificate and calibrated retention. | Closest to the mass-correction/certificate framing; CORE is broader and empirical, taugap is a formal worst-case analysis of the merging term. |
| Error Certificates (`2607.21475`) | Poisson sampling with known inclusion probabilities; deterministic impossibility result. | Identifiable per-step eviction error under randomization; no consistent deterministic self-certificate. | Explains why a deterministic radius/count bound must be conservative. taugap's certificate is a valid upper bound, not an estimator of realized error. |
| VerKV (`2611.11319`) | Pivotal tokens + token-level sketch + CPU-resident full cache; `(ε, δ)` attention guarantee; fetch on failure. | Bounded attention error with a controlled fetch rate. | The `answer`/`answer_partial` fallback architecture is a deterministic analogue; VerKV's sketch is the tighter alternative. |
| VeriCache (`2605.17613`) | Draft with compressed KV, verify against full KV. | Identical output to full-cache decoding. | System-level verification; taugap does not implement a serving path. |
| Compactor (`2507.08143`) | Approximate leverage scores; query-agnostic compression. | Empirical quality at 20% retention. | A strong query-agnostic eviction baseline for P4. |
| Behavior-Preserving (`2610.06479`) | Score evictions by KL to the full-cache next-token distribution. | Empirical behavior preservation. | A different target (predictive behavior) than the attention-TV certificate. |

## Novelty boundary

The count/mass correction itself is not new: KeepKV's Electoral Votes, SelKV's attention-ratio compensation, and CORE's mass-preserving writes all address attention sag. The distinct part of taugap is:

1. a machine-checked, sharp `tanh(Rρ/2)` TV bound for log-biased merging;
2. a machine-checked eviction blindspot and orthogonal floor that separate online from oracle decisions;
3. a reference measurement showing the count bias is practically significant, and that the value radius (not the key radius) is the output-certificate bottleneck.

The paper should not claim a new practical compression method or a new certificate architecture without a full baseline comparison.

## Adaptive sparse KV fetch and the v1.1 boundary

Adaptive sparse attention itself is already published. Quest supplies query-aware page bounds and fixed top-$k$ fetch; InfLLM supplies block-level representative keys with fixed top-$k$ blocks, sinks, and a local window; RetrievalAttention integrates an ANNS index and documents the prefill/query OOD gap; Twilight replaces a fixed budget with hierarchical top-$p$ pruning on top of sparse attention. None of these mechanisms is a taugap contribution.

After centroid-gap v1.1, the defensible contribution is:

1. machine-checked Lean upper and lower bounds that connect IVF routing ($\tau\to0$) and softmax attention ($\tau=1$) through the temperature-$\tau$ sandwich and the per-list `log |C|` bias;
2. measuring that the two deterministic certificates tested here (ball and box from block summaries) read 66--81% of KV on GPT-2 and 99.7--100% on Qwen. This is empirical for those two certificates, not a lower bound for all summary-based certificates; it parallels centroid-gap's measured IVF cost of exact stopping;
3. measuring equal-error oracle gaps and simple patience stopping against fixed top-$k$, with fit/report query splits, prompt-clustered CIs, and the learned-slot ceiling.

The count bias must be credited to ToMe proportional attention (`2210.09461`) and SemantiCache (`2603.14303`). The paper should position Quest/InfLLM as fixed-budget block-fetch baselines, RetrievalAttention for the OOD query/key observation, and Twilight for adaptive top-$p$ budgeting. It should not present adaptive sparse attention, a learned top-$p$ budget, or an ANNS index as new.

## December 2026 scan: long-context sparsity, per-head budgets, certified sampling

Web scan on 2026-12-03 (abstracts and search snippets only; read in full before citing details). Most of the long-context adaptive-fetch story is already published:

| Work | What it covers | Relation to taugap |
|---|---|---|
| Long-Context Generalization with Sparse Attention (`2506.16640`) | Softmax needs logit gap Δ ≥ ln((n−k)/k · c/(1−c)) to keep concentration c on k tokens: the gap must grow like log n | Covers the "log n gap" condition; do not claim it |
| Beyond Sparse Weights: When Is Attention Compressible? (`2608.21541`) | Ranked gap-profile envelopes decide whether a coverage budget is length-independent; 4K-fitted profiles mispredict 128K budgets by >1.5×; CertKV tail-summary slot | Covers the sharp/diffuse "split" theorem and the scaling experiment |
| On the Trade-off Between Information Loss and Generalization in Sparse Attention (`2610.04424`) | Truncation-mass lower bounds grow with L for O(L^a) or O(log L) budgets | Long-context floor for sublinear budgets |
| Certified Sparse Attention via Perturbed Retrieval (`2610.24991`) | Exp(1)-perturbed retrieval = sampling ∝ attention; per-head certified stopping; reported O(ε⁻² log 1/δ) reads independent of n | Randomized certificate side of the deterministic/randomized separation; overlaps "top fetch + sampled tail" |
| Error Certificates for KV-Cache Eviction (`2607.21475`, already above) | Deterministic impossibility plus randomized design | With `2610.24991`, the deterministic-vs-randomized separation is largely published; taugap's ball/box measurement is an empirical deterministic data point, not a new impossibility result |
| RTPurbo; Mosaic (`2605.07719`); QASparse (`2611.29280`); AB-Sparse (`2605.12110`); The Sparse Frontier (`2504.17768`) | Per-head budget spread (RTPurbo: 21 vs 24,621 tokens for 90% mass at 64K), fitted per-head growth, per-head/per-query budgets, adaptive block size | Per-head adaptive budgets are published |
| RefineKV (`2611.28171`); VerKV (`2611.11319`) | Cluster representatives, expand clusters by an attention-error bound | Same structure as `answer_partial` fallback |
| Coverage-Verified Sparse Attention (`2611.10634`) | Closed-loop coverage checks during decoding | Overlaps an "attention auditor" tool |
| Haris & Onak (`2502.15955`); Nearly Optimal Attention Coresets (`2605.05602`) | Memory lower bounds / coresets (to read) | May already state the covering-number ceiling/floor in ambient dimension |
| Mussmann & Ermon (2016); Mussmann, Levy & Ermon (UAI 2017) | MIPS top-k + sampled tail to estimate log-linear partition functions | Classical prior art for "top fetch + sampled tail" |
| DuoAttention; RazorAttention; DeepSeek NSA | Retrieval heads keep full KV, others compressed; NSA selection + compression branches | Empirical form of the sharp/diffuse split |

Classical results (see `correspondences.md`):

- Birkhoff–Hilbert contraction. `TV(p,q) ≤ tanh(osc/4)`, sharp. taugap's `tanh(Rρ/2)` (osc = 2Rρ) and the unbiased gap `(√m−1)/(√m+1) = tanh(log m/4)` (osc = log m) are both instances. Cite it; the tanh bound is not new mathematics.
- ε-DP ⇒ `TV ≤ tanh(ε/2)` (Kairouz, Oh, Viswanath 2015); softmax = exponential mechanism.
- Nested logit inclusive value `log Σ e^V` and the red-bus/blue-bus (IIA) paradox: the `log |C|` bias and the duplicate-key gap in econometrics.

Updated novelty boundary: what remains distinct is (1) machine-checked Lean statements of these bounds and floors for KV caches; (2) the IVF ↔ attention link through the temperature-τ sandwich; (3) measurements on real models (count bias, measured cost of the tested certificates, equal-error fixed vs patience vs oracle). Untested candidates: query-aware/GL(d)-tightened certificates, intrinsic-dimension covering-number law, and the selection-vs-certification trade-off (see `correspondences.md` §7–8).

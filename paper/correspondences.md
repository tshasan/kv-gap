# Correspondences: where taugap's bounds appear elsewhere

2026-12-03. A map of where taugap's bounds appear in other literature. Status per row: "verified" (identity checked numerically here), "analogy" (same shape, map not yet proved), "to check" (literature claim not yet read in full).

## 1. The central identity: taugap's bounds are the Birkhoff–Hilbert contraction bound

For probability vectors `p, q`, write the Hilbert projective oscillation

```
osc(p, q) = max_i log(p_i/q_i) − min_i log(p_i/q_i).
```

Classical bound (Birkhoff 1957; used in filtering stability and Perron–Frobenius theory):

```
TV(p, q) ≤ tanh(osc(p, q) / 4),   sharp.
```

Both taugap headline bounds are this one inequality:

| taugap result | Logit perturbation | osc | Bound |
|---|---|---:|---|
| Log-biased merging (`MergingBound.lean`) | each logit moves by at most `Rρ` | `2Rρ` | `tanh(Rρ/2)` |
| Unbiased merging gap, worst case over Δ (`EvictionTrap.lean`) | one cluster's logit misses `log m` | `log m` | `tanh(log m / 4) = (√m−1)/(√m+1)` |

Verified (`checks/check_correspondences.py`; first run as a numpy scratch script): over 200k random and extremal softmax perturbations, `max TV / tanh(osc/4) = 0.99999999955` (never above 1, attained). `(√m−1)/(√m+1) = tanh(log m/4)` matches the direct maximization of the gap formula for m = 2, 4, 9, 100, 10⁴.

Consequence: the `tanh(Rρ/2)` bound and the `(√m−1)/(√m+1)` gap are one theorem (Hilbert-metric contraction) applied to two perturbations. This is a cleaner statement for the paper and a single Lean lemma could replace both proofs.

## 2. Dictionary

| taugap object | Field | Counterpart | Status |
|---|---|---|---|
| `TV ≤ tanh(osc/4)` for softmax under bounded logit shift | Projective geometry / filtering | Birkhoff contraction coefficient `tanh(Δ/4)` of a positive operator with projective diameter Δ | verified |
| Same function | Differential privacy | ε-DP implies `TV ≤ (e^ε−1)/(e^ε+1) = tanh(ε/2)`; softmax over scores = exponential mechanism; two-cluster sharpness witness ↔ randomized response (the extremal mechanism) | verified identity; map is analogy |
| `(√m−1)/(√m+1)` worst unbiased gap | Optimization | Conjugate-gradient / Chebyshev rate `(√κ−1)/(√κ+1)` with κ = m; Kantorovich inequality | formula only (analogy) |
| `log |C|` count bias | Statistical physics | Entropy (degeneracy) term of a coarse-grained free energy: `log Σ_{i∈C} e^{s_i} = s_c + log |C| ± Rρ` (block-spin renormalization) | analogy, standard |
| Temperature-τ sandwich, τ→0 gives IVF max routing | Tropical geometry | Maslov dequantization: `τ·logsumexp(x/τ) → max`; IVF routing = tropical attention | standard |
| Eviction: cumulative score (H2O), window (SnapKV), oracle | Online algorithms (paging) | LFU (not competitive), LRU (k-competitive), Belady (offline optimal) | analogy |
| Eviction trap: score-based eviction can drop a key with > 1−ε of next mass | Paging | LFU's unbounded competitive ratio | analogy |
| Deterministic certificate from block summaries must read ~everything (price of certainty, e^{Rρ} slack) | Search / databases | A* with heuristic error: nodes expanded grow exponentially in heuristic error unless it is logarithmic (Pohl, Gaschnig); Fagin's Threshold Algorithm (instance-optimal among deterministic top-k) | analogy, to check |
| Randomized certificate, `O(ε⁻² log 1/δ)` reads independent of n (arXiv 2610.24991) | Paging / Monte Carlo | Randomized marking: `O(log k)` vs deterministic `k` (same det/rand separation shape); Hoeffding | analogy |
| Top fetch + sampled tail | ML (log-linear models) | MIPS top-k + uniform tail sample to estimate partition functions (Mussmann & Ermon 2016; Mussmann, Levy, Ermon 2017); Gumbel-max / perturb-and-MAP = Exp(1) perturbed retrieval | to check (prior art) |
| Fixed budget works iff logit gap grows like `log n` | Statistical physics | Random Energy Model (Derrida): condensed (frozen) phase iff `σ > √(2 log n)`; modern Hopfield β-regimes (Ramsauer et al. 2020: averaging vs metastable vs single-pattern) | tested below |
| Orthogonal floor `e^R/(e^R+B)`, covering radius ≥ 1/√2 | Information theory / approximation | Packing lower bounds, Kolmogorov n-width, rate–distortion for B-slot quantizers | analogy |

## 3. Transferred prediction tested now: REM phase predicts head sparsity

REM predicts that softmax over n roughly Gaussian logits with spread σ is concentrated on a few entries iff

```
β = σ / √(2 ln n) > 1.
```

Test on the committed Qwen2.5-1.5B-Instruct dumps (10 prompts × ~2,046 tokens, layers 0/9/18/27, heads 0/1/6/7 (indexed here as L0–L3, H0–H3), 8 queries each; 1,280 query rows). Logit spread taken from `log attn` over causal keys with the sink token 0 removed; `k90 frac` = fraction of keys needed for 90% of the remaining mass.

| β range | rows | median k90 frac |
|---|---:|---:|
| < 0.5 | 445 | 0.208 |
| 0.5–0.75 | 542 | 0.081 |
| 0.75–1 | 133 | 0.071 |
| 1–1.5 | 0 | — |
| ≥ 1.5 | 140 | 0.0005 |

Spearman(β, k90 frac) = −0.59 across rows. Rows split into two groups with an empty band at 1–1.5: β ≥ 1.5 rows (layer 0, heads 1 and 6) need ~1 key for 90% mass (frozen phase); the rest need 7–21% of keys.

Read: the REM criterion separates the frozen heads cleanly, as predicted. Below β = 1 it is only a rough ranking: some heads with β ≈ 0.5 are still concentrated (layer 9 head 0: 0.5% of keys), which Gaussian REM does not predict; heavy-tailed logits are the likely reason.

Limits: one context length (cannot test the `√(2 ln n)` scaling, which is the actual prediction), 16 heads, sink removed by hand, ad-hoc scratch run (not yet a Nix app or committed check). Prior art: Scalable-Softmax and arXiv 2506.16640 / 2608.21541 already derive the `log n` gap condition; modern Hopfield networks already describe β regimes. The REM framing is a known physics lens, not a new result by itself.

## 4. What the correspondences suggest proving (transfer list)

Ranked by value × feasibility:

1. One Hilbert-metric lemma in Lean. `TV(softmax x, softmax y) ≤ tanh(osc(x−y)/4)`; derive `tanh(Rρ/2)` and the `(√m−1)/(√m+1)` gap as corollaries. Simplifies the paper and is a natural Mathlib contribution. (Check whether Mathlib has the Hilbert projective metric.)
2. Deterministic vs randomized certification separation, in paging form: deterministic summary-based fetch needs Ω(n) reads on some input (from the orthogonal floor), randomized needs `O(ε⁻² log 1/δ)`. Paging and A* supply the proof templates. Check arXiv 2607.21475 and 2610.24991 first.
3. KV eviction as paging with a query adversary: competitive-ratio bounds for window (LRU-like) and cumulative (LFU-like) eviction; randomized eviction with `O(log B)` ratio. Check for existing "KV eviction competitive ratio" work.
4. Layer composition via contraction. Attention rows are positive stochastic maps, so Birkhoff contraction suggests per-layer errors can shrink rather than add across depth (related to rank-collapse results, Dong et al. 2021). Analogy only; needs residual connections handled.
5. REM scaling test. Re-run section 3 at 2k / 8k / 32k tokens: does β track concentration across n as `√(2 ln n)` predicts, per head? Cheap with the existing RoPE collector; would need its own Nix app.

## 5. Sources to read before any claim

- Birkhoff (1957), Bushell (1973) on the Hilbert metric; Atar & Zeitouni (1997) and Le Gland & Oudjane (2004) for `tanh(Δ/4)` in filtering.
- Kairouz, Oh, Viswanath (2015) for DP ↔ TV.
- Derrida (1981) Random Energy Model; Ramsauer et al. (2020) modern Hopfield networks.
- Sleator & Tarjan (1985); Fiat et al. (1991) randomized marking.
- Fagin, Lotem, Naor (2003) Threshold Algorithm; Pohl (1977), Gaschnig (1979) on A* error.
- Mussmann & Ermon (2016); Mussmann, Levy, Ermon (2017).
- arXiv 2506.16640, 2608.21541, 2610.04424, 2610.24991, 2607.21475.

## 6. Pushing further: one object, three parameters

Everything above is one object: a Gibbs distribution `p_τ(i) ∝ exp(s_i / τ)` over a finite set, under a perturbation of its energies `s`. Three parameters place every result in the program:

| Parameter | Meaning | Governs |
|---|---|---|
| `τ` (temperature) | τ = 1 attention; τ → 0 max routing (IVF, top-k MoE, greedy decoding) | how sensitive the output is to perturbation: `TV ≤ tanh(osc / (4τ))` |
| `osc` (Hilbert oscillation of the perturbation) | merging `2Rρ`, missing bias `log m`, quantization, low rank, draft-vs-target logits | the size of the error |
| covering number of the keys at radius `2·artanh(ε)/R` | how many slots any B-slot cache needs | ceiling (farthest-first k-center) and floor (packing) meet up to a factor 2 in radius |

Consequences (status: derivations sketched, not yet proved or tested):

1. Price of certainty is the τ → 0 limit of Birkhoff. `tanh(osc/(4τ)) → 1` for any `osc > 0`: at zero temperature any perturbation can flip the argmax, so certification must inspect every near-tie. centroid-gap's Thm D (IVF) and taugap's e^{Rρ} slack are the two ends of one curve in τ.
2. Speculative decoding. Acceptance probability is exactly `1 − TV(p_draft, p_target)` (Leviathan et al.). So a draft whose logits stay within oscillation `osc` of the target's has acceptance `≥ 1 − tanh(osc/(4τ))` at sampling temperature τ, sharp. Links `llm-bounds.md` axis 4 to the same lemma.
3. Other axes, same lemma. Quantized LM head, quantized/low-rank router (MoE), RoPE-band truncation, KV quantization: each needs only its logit-shift bound.
4. Minimax slots = metric entropy. `B*(ε) ≈ N(keys, 2·artanh(ε)/R)`. Metric-entropy theory then predicts certified compression is hopeless unless keys have low intrinsic (doubling) dimension. Testable: estimate covering numbers of real key sets at several radii.
5. Depth as filtering. Birkhoff contraction is how hidden Markov filters forget their initial condition. If attention layers contract the Hilbert metric, early-layer compression errors fade with depth. Residual connections and MLPs break positivity, so this needs care.

Where the correspondence stops: residual streams and MLPs are not positive maps; tasks score logits, not attention TV; and at τ = 0 the theory gives only worst-case statements. The analogy to the Langlands program is in spirit only (a dictionary between fields that transfers theorems), not in mathematical content.

## 7. More symmetries and correspondences (not yet tested)

| # | Symmetry / correspondence | Exact or analogy | What it gives |
|---|---|---|---|
| 1 | GL(d) gauge symmetry: `⟨q,k⟩ = ⟨Aq, A⁻ᵀk⟩` for any invertible A. The certificate `‖q‖·ρ` is not invariant, so minimize it: `|⟨q,k−k̄⟩| ≤ ‖Aq‖·‖A⁻ᵀ(k−k̄)‖` (any norm and its dual) | exact | Free tightening of every certificate (whitening, per-band or per-cluster ellipsoids). Most practical item here |
| 2 | Softmax shift symmetry (logits + c) and value translation (output equivariant) | exact | Gauge choice for bias and value centering (already used in the shift-invariant output bound) |
| 3 | Yao's minimax principle (deterministic vs randomized algorithms) | exact tool | Standard proof route for the deterministic-vs-randomized certificate separation |
| 4 | One-way communication complexity (cache = message from key holder to query holder; Index / Gap-Hamming) | exact tool | Memory floors at long context; likely the route used by Haris & Onak (to check) |
| 5 | Hoeffding's lemma `log E e^X ≤ (b−a)²/8` | exact | Mean-representative bound `≈ (Rρ)²/8` in TODO §T; second-order KL certificate `KL ≤ osc²/8` |
| 6 | Nested logit / red-bus–blue-bus paradox (econometrics): softmax = logit choice; `log |C|` = inclusive value `log Σ e^V`; duplicate keys inflating mass = IIA failure | exact | Clean exposition of the unbiased-merging gap; estimation theory for per-group biases |
| 7 | RoPE = characters of SO(2)^{d/2}; attention per band is a trigonometric sum | exact structure | Nyquist-type bounds: low-frequency bands compress by position pooling, high-frequency bands do not; per-band certificate |
| 8 | Kernel quadrature / Koksma–Hlawka (attention output = integral under a Gibbs measure; slots = quadrature nodes) | analogy | Output error ≤ discrepancy of slots × variation of values over keys: separates key geometry from value smoothness |
| 9 | Kernel eigen-decay / Nyström for `exp(⟨q,k⟩)` | analogy | Spectral version of compressibility (effective dimension), alternative to covering numbers; overlaps attention-coreset work |
| 10 | Dobrushin ergodicity coefficient (Markov chains) | analogy | Error propagation through stacked attention (with Birkhoff contraction, §6.5) |
| 11 | Hill numbers `exp(H(p))` (ecology): effective number of attended tokens | exact definition | A per-head compressibility statistic for the evaluator |

## 8. Synthesis (working hypothesis)

Attention is a Gibbs choice over keys. One dimensionless quantity, the score spread relative to temperature (`Rρ/τ` for a summary, `σ/√(2 ln n)` for a whole head), places each head in one of two regimes:

| | Sharp regime (retrieval, frozen phase) | Diffuse regime (aggregation, high temperature) |
|---|---|---|
| Mass | few keys | many keys |
| Cheap heuristic | select / fetch top blocks | summarize (merge with `log |C|`) or sample |
| Guarantee from summaries | impossible in the worst case (price of certainty; `tanh(osc/4τ) → 1`) | easy (`tanh(osc/4τ)` small) |
| Memory floor | covering number of keys at radius ~`2ετ/R` (large) | small |

Claim: selection and certification trade off. Heads that are easy to sparsify are hard to certify and vice versa; mixed heads need both (exact top fetch + summarized or sampled tail), which is the structure NSA and DuoAttention arrived at empirically.

Status: Birkhoff bound and floors proved (Lean or classical); REM split weakly supported on 16 Qwen heads at one length; covering-number law, τ-curve and the trade-off itself not yet tested.

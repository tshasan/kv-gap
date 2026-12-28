#!/usr/bin/env python3
"""End-to-end check of impute-versus-drop sparse attention inside a real model.

Every attention layer of a Hugging Face causal LM is replaced by a registered
attention function (``transformers.AttentionInterface``) that, for each query
position ``t`` and each query head, reads

* the sink token 0,
* a local window: all tokens from ``32 * (t // 32 - 2)`` to ``t`` (64--95 tokens,
  block-aligned so prefix blocks are complete),
* prefix blocks: contiguous 32-token blocks wholly before the local window
  (block 0 excludes the sink), selected greedily by the ball log-mass bound
  ``log m_j + <q,c_j>/tau + ||q|| rho_j / tau`` (the ``mass_bound`` routing of
  ``impute_vs_drop.py``) until ``ceil(B * n_prefix_blocks)`` blocks are read.

Methods (``tau = 1 / module.scaling``):

``full``       exact causal attention (computed by this function, fp32);
``drop``       softmax renormalized over the read tokens;
``impute``     each unread prefix block j adds mass ``m_j exp(<q,c_j>/tau)`` with
               value ``vbar_j`` (Lean ``imputed``);
``mass_only``  imputed mass in the normalizer, value 0.

All attention arithmetic is fp32 on bf16 q/k/v; weights are bf16.

Protocol (what is approximated):
  perplexity: dense prefill of the first half of each sequence, sparse attention
    for every query in the second half (teacher forcing, the "dense prefill,
    sparse decode" protocol of Quest-style KV selection); only next-token NLL
    of the second half is scored, so every scored token is predicted from
    hidden states computed with sparse attention at every layer from the
    midpoint on.  Keys/values of second-half tokens are themselves produced by
    sparse attention.
  needle: the haystack (everything before the question suffix) is prefilled
    densely once per trial; the question suffix and every greedy decode step
    use sparse attention.
v1 used only contiguous 32-token blocks.  v2 (``--task ppl2``, results in
``results/sparse_eval_v2``) adds, without touching the v1 block code path:
  * more documents (``fineweb_edu_long_v2.jsonl``: the first 80 rows of
    FineWeb-edu sample-10BT shard 000_00000 with token_count >= 5500, whose
    first 8 rows are exactly the v1 documents), a per-document cache seeded
    from the v1 per-document results, and paired bootstrap CIs (``--task report``);
  * ``--grouping kmeans``: at every layer of the scored forward pass, keys of
    tokens 1 .. A-1, where A = L/2 - 64 is the local-window start of the first
    scored query (so this region is wholly prefix for every scored query and is
    never in anyone's local window), are clustered once per KV head by Lloyd
    k-means (Euclidean, post-RoPE keys, round((A-1)/32) clusters = mean size 32,
    10 iterations, deterministic random init).  Tokens from A on (second-half
    tokens that become prefix as the query advances) keep contiguous 32-token
    blocks.  Sink and local window are always read exactly.  Routing (ball
    mass bound with the cluster's own centroid/radius), budget rule and the
    impute formula are unchanged.  Approximation: the clustering sees only the
    keys of the dense half, not the later keys (it is "causal" for every
    scored query); clusters are not refined as decoding proceeds.
  * a per-head probe inside the impute forward pass: at every layer, for every
    query head and every scored position t = 7 mod 16, the exact, drop and
    impute attention outputs are computed from the same q/k/v (those of the
    impute trajectory) and their squared L2 errors against exact are summed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import platform
import random
import re
import sys
import time

import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import collect_attention as ca  # noqa: E402
import rope_collector as rc  # noqa: E402

CODE_VERSION = "sparse_eval-v1"   # block path; unchanged in v2 so v1 caches stay valid
KMEANS_VERSION = "kmeans-v1"
PROBE_EVERY, PROBE_PHASE = 16, 7
NEEDLE_VERSION = "needle-v2"  # early stop once the decoded number ends
BLOCK = 32
LOCAL_BLOCKS = 2  # local window = last 2 full blocks + current partial block
OUT = HERE / "results/sparse_eval"
OUT2 = HERE / "results/sparse_eval_v2"
FINEWEB2 = OUT2 / "fineweb_edu_long_v2.jsonl"
FINEWEB = HERE / "results/impute/fineweb_edu_long.jsonl"

# Mutable attention configuration read by the registered function.
CFG = {"method": "full", "budget": 1.0, "sparse_start": 0, "max_elems": 1 << 26,
       "grouping": "block", "probe": None}


# ---------------------------------------------------------------------------
# Attention


def block_stats(k, v):
    """Per-KV-head stats of complete 32-token blocks; token 0 (sink) excluded.

    k, v: [KV, K, d] fp32.  Returns logcnt [G], cen [KV,G,d], vbar, rho [KV,G].
    """
    kv, K, d = k.shape
    G = K // BLOCK
    w = torch.ones(G, BLOCK, device=k.device)
    if G:
        w[0, 0] = 0.0
    ks = k[:, : G * BLOCK].view(kv, G, BLOCK, d)
    vs = v[:, : G * BLOCK].view(kv, G, BLOCK, d)
    cnt = w.sum(1)
    cen = (ks * w[None, :, :, None]).sum(2) / cnt[None, :, None]
    vbar = (vs * w[None, :, :, None]).sum(2) / cnt[None, :, None]
    dist = (ks - cen[:, :, None]).norm(dim=-1) * w[None]
    rho = dist.amax(-1)
    return torch.log(cnt), cen, vbar, rho


def attend_chunk(q, k, v, pos, scale, method, budget, stats):
    """q [H,C,d], k/v [H,K,d] (K = last query pos + 1), pos [C] absolute."""
    H, C, d = q.shape
    K = k.shape[1]
    kpos = torch.arange(K, device=q.device)
    s = (q @ k.transpose(1, 2)) * scale                      # [H,C,K]
    causal = kpos[None, :] <= pos[:, None]                   # [C,K]
    if method == "full":
        p = torch.softmax(s.masked_fill(~causal, -math.inf), -1)
        return p @ v
    logcnt, cen, vbar, rho = stats                            # cen [H,G,d]
    G = cen.shape[1]
    npre = (pos // BLOCK - LOCAL_BLOCKS).clamp_min(0)         # [C]
    local_start = npre * BLOCK
    validb = torch.arange(G, device=q.device)[None, :] < npre[:, None]  # [C,G]
    qc = (q @ cen.transpose(1, 2)) * scale                   # [H,C,G]
    ub = logcnt + qc + q.norm(dim=-1)[..., None] * rho[:, None, :] * scale
    ub = ub.masked_fill(~validb[None], -math.inf)
    order = torch.argsort(ub, dim=-1, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(-1, order, torch.arange(G, device=q.device).expand_as(order))
    nb = torch.ceil(budget * npre.double() - 1e-9).long()
    nb = torch.where(npre > 0, nb.clamp_min(1), nb)
    readb = (rank < nb[None, :, None]) & validb[None]         # [H,C,G]
    tok_blk = (kpos // BLOCK).clamp_max(max(G - 1, 0))
    if G:
        readt = readb[:, :, tok_blk] & (kpos < local_start[:, None])[None]
    else:
        readt = torch.zeros(H, C, K, dtype=torch.bool, device=q.device)
    readt = readt | ((kpos[None, :] >= local_start[:, None]) & causal)[None]
    readt[:, :, 0] = True
    if CFG.get("_stash") is not None:  # probe only: fraction of prefix tokens read
        pre = (kpos[None, :] < local_start[:, None]) & (kpos[None, :] > 0)
        CFG["_stash"].append(float((readt & pre[None]).sum() / (pre.sum() * H).clamp_min(1)))
    logits = s.masked_fill(~readt, -math.inf)
    if method == "drop":
        return torch.softmax(logits, -1) @ v
    unread = validb[None] & ~readb
    imp = (logcnt + qc).masked_fill(~unread, -math.inf)
    p = torch.softmax(torch.cat([logits, imp], -1), -1)
    out = p[..., :K] @ v
    if method == "impute":
        out = out + p[..., K:] @ vbar
    elif method != "mass_only":
        raise ValueError(method)
    return out


def kmeans_batched(x, G, iters=10, seed=0):
    """Lloyd k-means per head: x [KV,n,d] -> labels [KV,n]."""
    kv, n, d = x.shape
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.stack([torch.randperm(n, generator=g)[:G] for _ in range(kv)]).to(x.device)
    cen = torch.gather(x, 1, idx[..., None].expand(kv, G, d)).clone()
    for _ in range(iters):
        lab = torch.cdist(x, cen).argmin(-1)
        oh = F.one_hot(lab, G).to(x.dtype)                    # [KV,n,G]
        cnt = oh.sum(1)
        new = oh.transpose(1, 2) @ x / cnt.clamp_min(1)[..., None]
        cen = torch.where(cnt[..., None] > 0, new, cen)
    return torch.cdist(x, cen).argmin(-1)


def kmeans_groups(k, v, start):
    """Group labels/stats: k-means on tokens 1..A-1, 32-blocks from A on.

    Returns lab [KV,K] (-1 = sink), gend [G] (last position a group may hold,
    used for validity: group valid for query t iff gend < local_start(t)),
    logcnt [KV,G], cen [KV,G,d], vbar [KV,G,d], rho [KV,G].
    """
    kv, K, d = k.shape
    A = start - LOCAL_BLOCKS * BLOCK
    assert A % BLOCK == 0 and A > BLOCK
    Gk = max(1, round((A - 1) / BLOCK))
    lab_k = kmeans_batched(k[:, 1:A], Gk)
    nb = max(1, -(-(K - A) // BLOCK))                         # blocks from A (last may be partial)
    lab = torch.full((kv, K), -1, dtype=torch.long, device=k.device)
    lab[:, 1:A] = lab_k
    if K > A:
        lab[:, A:] = Gk + (torch.arange(A, K, device=k.device) - A) // BLOCK
    G = Gk + nb
    gend = torch.cat([torch.full((Gk,), A - 1, device=k.device, dtype=torch.long),
                      A + BLOCK * torch.arange(1, nb + 1, device=k.device) - 1])
    # a trailing partial block gets gend >= K and is never valid
    m = lab >= 0
    li = lab.clamp_min(0)
    cnt = torch.zeros(kv, G, device=k.device).scatter_add_(1, li, m.float())
    cen = torch.zeros(kv, G, d, device=k.device).scatter_add_(
        1, li[..., None].expand(kv, K, d), k * m[..., None])
    vbar = torch.zeros(kv, G, d, device=k.device).scatter_add_(
        1, li[..., None].expand(kv, K, d), v * m[..., None])
    cen = cen / cnt.clamp_min(1)[..., None]
    vbar = vbar / cnt.clamp_min(1)[..., None]
    dist = (k - torch.gather(cen, 1, li[..., None].expand(kv, K, d))).norm(dim=-1) * m
    rho = torch.zeros(kv, G, device=k.device).scatter_reduce_(1, li, dist, "amax")
    logcnt = torch.log(cnt)                                   # -inf for empty clusters
    return lab, gend, logcnt, cen, vbar, rho


def attend_chunk_groups(q, k, v, pos, scale, method, budget, gstats):
    """Same semantics as attend_chunk with arbitrary per-head token groups."""
    H, C, d = q.shape
    K = k.shape[1]
    kpos = torch.arange(K, device=q.device)
    s = (q @ k.transpose(1, 2)) * scale
    causal = kpos[None, :] <= pos[:, None]
    if method == "full":
        return torch.softmax(s.masked_fill(~causal, -math.inf), -1) @ v
    lab, gend, logcnt, cen, vbar, rho = gstats                # per query head
    G = cen.shape[1]
    lab = lab[:, :K]
    local_start = (pos // BLOCK - LOCAL_BLOCKS).clamp_min(0) * BLOCK
    validg = (gend[None, :] < local_start[:, None])[None] & torch.isfinite(logcnt)[:, None, :]
    nval = validg.sum(-1)                                     # [H,C]
    qc = (q @ cen.transpose(1, 2)) * scale
    ub = logcnt[:, None] + qc + q.norm(dim=-1)[..., None] * rho[:, None, :] * scale
    ub = ub.masked_fill(~validg, -math.inf)
    order = torch.argsort(ub, dim=-1, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(-1, order, torch.arange(G, device=q.device).expand_as(order))
    nb = torch.ceil(budget * nval.double() - 1e-9).long()
    nb = torch.where(nval > 0, nb.clamp_min(1), nb)
    readg = (rank < nb[..., None]) & validg                   # [H,C,G]
    readg_x = torch.cat([readg, torch.ones_like(readg[..., :1])], -1)
    li = torch.where(lab >= 0, lab, G)
    readt = torch.gather(readg_x, 2, li[:, None, :].expand(H, C, K))
    readt = (readt & (kpos < local_start[:, None])[None]) | \
        ((kpos[None, :] >= local_start[:, None]) & causal)[None]
    readt[:, :, 0] = True
    if CFG.get("_stash") is not None:  # probe only: fraction of prefix tokens read
        pre = (kpos[None, :] < local_start[:, None]) & (kpos[None, :] > 0)
        CFG["_stash"].append(float((readt & pre[None]).sum() / (pre.sum() * H).clamp_min(1)))
    logits = s.masked_fill(~readt, -math.inf)
    if method == "drop":
        return torch.softmax(logits, -1) @ v
    unread = validg & ~readg
    imp = (logcnt[:, None] + qc).masked_fill(~unread, -math.inf)
    p = torch.softmax(torch.cat([logits, imp], -1), -1)
    out = p[..., :K] @ v
    if method == "impute":
        out = out + p[..., K:] @ vbar
    elif method != "mass_only":
        raise ValueError(method)
    return out


def probe_rows(fn, q, k, v, pos, scale, budget, stats, layer):
    """Accumulate exact/drop/impute output errors for sampled rows into CFG['probe']."""
    sel = (pos % PROBE_EVERY) == PROBE_PHASE
    if not bool(sel.any()):
        return
    qs, ps = q[:, sel], pos[sel]
    o_f = fn(qs, k, v, ps, scale, "full", budget, stats)
    CFG["_stash"] = []
    o_d = fn(qs, k, v, ps, scale, "drop", budget, stats)
    rf = CFG["_stash"][0] if CFG["_stash"] else float("nan")
    CFG["_stash"] = None
    o_i = fn(qs, k, v, ps, scale, "impute", budget, stats)
    ed = (o_d - o_f).pow(2).sum(-1)                           # [H,c]
    ei = (o_i - o_f).pow(2).sum(-1)
    nf = o_f.pow(2).sum(-1)
    P = CFG["probe"]
    lay = P.setdefault(str(layer), {"err_drop_sq": 0.0, "err_imp_sq": 0.0, "norm_sq": 0.0,
                                    "rel_drop": 0.0, "rel_imp": 0.0, "imp_better": 0, "n": 0})
    lay["err_drop_sq"] += float(ed.sum())
    lay["err_imp_sq"] += float(ei.sum())
    lay["norm_sq"] += float(nf.sum())
    lay["rel_drop"] += float((ed.sqrt() / nf.sqrt().clamp_min(1e-12)).sum())
    lay["rel_imp"] += float((ei.sqrt() / nf.sqrt().clamp_min(1e-12)).sum())
    lay["imp_better"] += int((ei < ed).sum())
    lay["n"] += int(ed.numel())
    lay["read_frac_sum"] = lay.get("read_frac_sum", 0.0) + rf * int(sel.sum())
    lay["read_frac_n"] = lay.get("read_frac_n", 0) + int(sel.sum())


def sparse_attention(module, query, key, value, attention_mask, scaling=None,
                     dropout=0.0, **kwargs):
    """Registered attention: query [1,H,Q,d], key/value [1,KV,K,d]."""
    assert query.shape[0] == 1, "batch size 1 only"
    H, Q, d = query.shape[1:]
    KV, Kf = key.shape[1], key.shape[2]
    rep = H // KV
    scale = scaling if scaling is not None else d ** -0.5
    q = query[0].float()
    k = key[0].float()
    v = value[0].float()
    pos_all = torch.arange(Kf - Q, Kf, device=q.device)
    out = torch.empty(H, Q, d, device=q.device, dtype=torch.float32)
    method, budget, start = CFG["method"], CFG["budget"], CFG["sparse_start"]
    stats = None
    fn = attend_chunk
    if method != "full" and pos_all[-1] >= start:
        if CFG["grouping"] == "kmeans":
            fn = attend_chunk_groups
            lab, gend, logcnt, cen, vbar, rho = kmeans_groups(k, v, start)
            stats = (lab.repeat_interleave(rep, 0), gend, logcnt.repeat_interleave(rep, 0),
                     cen.repeat_interleave(rep, 0), vbar.repeat_interleave(rep, 0),
                     rho.repeat_interleave(rep, 0))
        else:
            logcnt, cen, vbar, rho = block_stats(k, v)
            stats = (logcnt, cen.repeat_interleave(rep, 0), vbar.repeat_interleave(rep, 0),
                     rho.repeat_interleave(rep, 0))
    kx = k.repeat_interleave(rep, 0)
    vx = v.repeat_interleave(rep, 0)
    i = 0
    while i < Q:
        last = int(pos_all[i])
        cq = max(BLOCK, min(Q - i, CFG["max_elems"] // (H * Kf)))
        cq = min(cq, Q - i)
        pos = pos_all[i:i + cq]
        dense = int(pos[-1]) < start
        if not dense and int(pos[0]) < start:  # split at the boundary
            cq = start - last
            pos = pos_all[i:i + cq]
            dense = True
        Kc = int(pos[-1]) + 1
        m = "full" if dense else method
        out[:, i:i + cq] = fn(q[:, i:i + cq], kx[:, :Kc], vx[:, :Kc], pos,
                              scale, m, budget, stats)
        if CFG["probe"] is not None and not dense:
            probe_rows(fn, q[:, i:i + cq], kx[:, :Kc], vx[:, :Kc], pos, scale, budget,
                       stats, getattr(module, "layer_idx", -1))
        i += cq
    return out.transpose(0, 1)[None].to(query.dtype), None


def register():
    from transformers import AttentionInterface
    AttentionInterface.register("taugap_sparse", sparse_attention)
    try:
        from transformers import AttentionMaskInterface
        from transformers.masking_utils import sdpa_mask
        AttentionMaskInterface.register("taugap_sparse", sdpa_mask)
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# Tasks


def fineweb_docs(tok, L, n, path=FINEWEB):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    out = []
    for row in rows:
        ids = tok(row["text"], add_special_tokens=False)["input_ids"]
        if len(ids) >= L:
            tag = "".join(ch for ch in row["id"] if ch.isalnum())[-8:]
            out.append((tag, ids[:L]))
        if len(out) == n:
            break
    return out


@torch.inference_mode()
def doc_nll(model, ids):
    """Sum and count of next-token NLL over the second half (fp32 log-softmax)."""
    L = len(ids)
    half = L // 2
    x = torch.tensor([ids], device="cuda")
    h = model.model(input_ids=x, use_cache=False).last_hidden_state[0]
    tot = 0.0
    n = 0
    for a in range(half, L - 1, 1024):
        b = min(a + 1024, L - 1)
        logits = model.lm_head(h[a:b]).float()
        tgt = x[0, a + 1:b + 1]
        tot += float(F.cross_entropy(logits, tgt, reduction="sum"))
        n += b - a
    return tot, n


def needle_prompts(tok, L, n_trials, depths, seed):
    """Passkey prompts with the key at a chosen depth (filler from collect_attention)."""
    rng = random.Random(seed)
    out = []
    for i in range(n_trials):
        depth = depths[i % len(depths)]
        passkey = f"{rng.randrange(10**5):05d}"
        key_sent = f"The secret passkey is {passkey}. "
        pool = ca._filler_sentences(rng, max(512, L))
        fixed = ca._token_count(tok, ca.HEADER + key_sent + ca.QUERY_SUFFIX) + 2
        counts = [ca._token_count(tok, s) for s in pool]
        sents, tot = [], 0
        for s, c in zip(pool, counts):
            if tot + c > L - fixed:
                break
            sents.append(s)
            tot += c

        def build(ss):
            cut = int(round(depth * len(ss)))
            hay = ca.HEADER + "".join(ss[:cut]) + key_sent + "".join(ss[cut:])
            return hay

        hay = build(sents)
        while len(tok(hay + ca.QUERY_SUFFIX)["input_ids"]) > L:
            sents.pop()
            hay = build(sents)
        hay_ids = tok(hay)["input_ids"]
        suf_ids = tok(ca.QUERY_SUFFIX, add_special_tokens=False)["input_ids"]
        out.append({"trial": i, "depth": depth, "passkey": passkey,
                    "hay": hay_ids, "suffix": suf_ids})
    return out


@torch.inference_mode()
def needle_run(model, tok, trial, configs, max_new):
    """Dense haystack prefill once; sparse suffix + greedy decode per config."""
    from transformers import DynamicCache
    hay = torch.tensor([trial["hay"]], device="cuda")
    n0 = hay.shape[1]
    CFG.update(method="full", budget=1.0, sparse_start=1 << 30)
    cache = DynamicCache(config=model.config)
    model(input_ids=hay, past_key_values=cache, use_cache=True, logits_to_keep=1)
    res = {}
    for name, method, budget in configs:
        extra = cache.get_seq_length() - n0
        if extra > 0:
            cache.crop(-extra)
        CFG.update(method=method, budget=budget, sparse_start=n0)
        x = torch.tensor([trial["suffix"]], device="cuda")
        gen = []
        for _ in range(max_new):
            o = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
            nxt = int(o.logits[0, -1].argmax())
            gen.append(nxt)
            x = torch.tensor([[nxt]], device="cuda")
            if re.search(r"\d\D", tok.decode(gen)):  # number finished: stop early
                break
        text = tok.decode(gen)
        res[name] = {"ok": trial["passkey"] in text, "out": text}
    return res


# ---------------------------------------------------------------------------
# v2: per-document cache, k-means grouping, probes, statistics


def v1_per_doc(slug, ctx):
    """(config name, doc tag) -> v1 per-doc record from the v1 aggregate caches."""
    out = {}
    for f in sorted((OUT / "cache").glob(f"ppl_{slug}_{ctx}_*.json")):
        r = json.loads(f.read_text())
        for d in r["per_doc"]:
            out[(r["name"], d["doc"])] = {**d, "source": f"v1:{f.name}"}
    return out


def ppl2(args, model, tok, base, slug, budgets, t0, load0):
    methods = [m for m in args.methods.split(",") if m != "full"]
    configs = [("full", "full", 1.0)] + [
        (f"{m}@{int(round(b * 100))}", m, b) for m in methods for b in budgets]
    docs = fineweb_docs(tok, args.ctx, args.docs, FINEWEB2)
    assert len(docs) == args.docs, f"only {len(docs)} docs with >= {args.ctx} tokens"
    cdir = OUT2 / "cache"
    cdir.mkdir(parents=True, exist_ok=True)
    v1 = v1_per_doc(slug, args.ctx) if "weights" not in base else {}
    ran = 0
    for name, method, b in configs:
        g = "block" if method == "full" else args.grouping
        tc, nnew = time.perf_counter(), 0
        for tag, ids in docs:
            extra = {"kmeans": KMEANS_VERSION} if g == "kmeans" else {}
            key = cfg_key(**base, task="ppl_doc", ctx=args.ctx, method=method, budget=b,
                          grouping=g, doc=tag, **extra)
            f = cdir / f"doc_{slug}_{args.ctx}_{g}_{name.replace('@', '_')}_{tag}_{key}.json"
            if f.exists():
                continue
            if g == "block" and (name, tag) in v1:
                rec = {"model": slug, "ctx": args.ctx, "name": name, "method": method,
                       "budget": b, "grouping": g, **v1[(name, tag)]}
            else:
                CFG.update(method=method, budget=b, sparse_start=len(ids) // 2,
                           grouping=g, probe={} if method == "impute" else None)
                td = time.perf_counter()
                sm, n = doc_nll(model, ids)
                rec = {"model": slug, "ctx": args.ctx, "name": name, "method": method,
                       "budget": b, "grouping": g, "doc": tag, "nll_sum": sm, "n": n, "source": "v2",
                       "sec": round(time.perf_counter() - td, 2),
                       "peak_vram_mb": round(rc.peak_vram_mb(), 1)}
                if CFG["probe"] is not None:
                    rec["probe"] = {"every": PROBE_EVERY, "phase": PROBE_PHASE,
                                    "trajectory": "impute", "per_layer": CFG["probe"]}
                CFG["probe"] = None
                nnew += 1
                ran += 1
            f.write_text(json.dumps(rec, indent=1) + "\n")
        print(name, g, "new", nnew, round(time.perf_counter() - tc, 1), "s", flush=True)
    meta = {"config": {**base, "task": "ppl2", "ctx": args.ctx, "grouping": args.grouping,
                       "docs": [t for t, _ in docs], "configs": configs,
                       "data": "experiments/results/sparse_eval_v2/fineweb_edu_long_v2.jsonl"},
            "new_doc_runs": ran, **env_meta(t0, load0)}
    g = args.grouping
    run = OUT2 / "runs"
    run.mkdir(exist_ok=True)
    (run / f"run_{slug}_{args.ctx}_{g}_{len(docs)}docs_{int(time.time())}.json").write_text(
        json.dumps(meta, indent=1) + "\n")
    print("done", meta["wall_clock_sec"], "s, peak vram", meta["peak_vram_mb"])


def _boot(fn, n, B=10000, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, n, (B, n), generator=g)
    vals = fn(idx)
    lo, hi = torch.quantile(vals.double(), torch.tensor([0.025, 0.975], dtype=torch.double))
    return float(lo), float(hi)


def _rank(x):
    x = torch.tensor(x, dtype=torch.double)
    order = torch.argsort(x)
    r = torch.empty_like(x)
    r[order] = torch.arange(len(x), dtype=torch.double)
    for v in torch.unique(x):  # average ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = _rank(a), _rank(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()))


def spearman_perm_p(a, b, B=20000, seed=0):
    r0 = abs(spearman(a, b))
    g = torch.Generator().manual_seed(seed)
    rb = _rank(b)
    ra = _rank(a)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    perm = torch.argsort(torch.rand(B, len(a), generator=g), dim=1)
    rs = (ra[perm] * rb).sum(1) / (ra.norm() * rb.norm())
    return float(((rs.abs() >= r0 - 1e-12).sum() + 1) / (B + 1))


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def report():
    """CPU-only: paired bootstrap CIs, probe summary, Spearman, McNemar."""
    recs = {}
    for f in sorted((OUT2 / "cache").glob("doc_*.json")):
        r = json.loads(f.read_text())
        recs.setdefault((r["model"], r["ctx"]), []).append(r)
    out = {"groups": {}, "correlation": None, "needle_mcnemar": {}}
    points = []
    for (slug, ctx), rs in sorted(recs.items()):
        full = {r["doc"]: r for r in rs if r["method"] == "full"}
        for g in ("block", "kmeans"):
            sub = [r for r in rs if r["grouping"] == g and r["method"] != "full"]
            if not sub:
                continue
            rows = {}
            for bud in sorted({r["budget"] for r in sub}):
                dd = {r["doc"]: r for r in sub if r["budget"] == bud and r["method"] == "drop"}
                ii = {r["doc"]: r for r in sub if r["budget"] == bud and r["method"] == "impute"}
                docs = sorted(set(dd) & set(ii) & set(full))
                if len(docs) < 2:
                    continue
                n = len(docs)
                def per(dct):
                    return torch.tensor([dct[d]["nll_sum"] / dct[d]["n"] for d in docs],
                                        dtype=torch.double)
                ntok = torch.tensor([full[d]["n"] for d in docs], dtype=torch.double)
                Sd = torch.tensor([dd[d]["nll_sum"] for d in docs], dtype=torch.double)
                Si = torch.tensor([ii[d]["nll_sum"] for d in docs], dtype=torch.double)
                Sf = torch.tensor([full[d]["nll_sum"] for d in docs], dtype=torch.double)
                pd_, pi_ = per(dd), per(ii)
                def agg(S, idx):
                    return S[idx].sum(-1) / ntok[idx].sum(-1)
                all_idx = torch.arange(n)[None]
                nll_d, nll_i, nll_f = (float(agg(S, all_idx)) for S in (Sd, Si, Sf))
                dnll = nll_i - nll_d
                ci_nll = _boot(lambda idx: agg(Si, idx) - agg(Sd, idx), n)
                ci_ppl = _boot(lambda idx: agg(Si, idx).exp() - agg(Sd, idx).exp(), n)
                ci_rec = _boot(lambda idx: 1 - (agg(Si, idx) - agg(Sf, idx)) /
                               (agg(Sd, idx) - agg(Sf, idx)), n)
                row = {"n_docs": n, "ppl_full": math.exp(nll_f), "ppl_drop": math.exp(nll_d),
                       "ppl_impute": math.exp(nll_i),
                       "dppl_impute_minus_drop": math.exp(nll_i) - math.exp(nll_d),
                       "dppl_ci95": ci_ppl, "dnll_impute_minus_drop": dnll, "dnll_ci95": ci_nll,
                       "dnll_drop_vs_full": nll_d - nll_f,
                       "gap_recovered": 1 - (nll_i - nll_f) / (nll_d - nll_f) if nll_d > nll_f else None,
                       "gap_recovered_ci95": ci_rec,
                       "docs_impute_better": int((pi_ < pd_).sum())}
                pr = [ii[d]["probe"]["per_layer"] for d in docs if "probe" in ii[d]]
                if pr:
                    tot = {k: sum(L[k] for P in pr for L in P.values())
                           for k in ("err_drop_sq", "err_imp_sq", "norm_sq", "rel_drop",
                                     "rel_imp", "imp_better", "n")}
                    row["probe"] = {
                        "n_docs": len(pr), "n_head_positions": tot["n"],
                        "rel_err_drop": tot["rel_drop"] / tot["n"],
                        "rel_err_impute": tot["rel_imp"] / tot["n"],
                        "sq_err_reduction": 1 - tot["err_imp_sq"] / tot["err_drop_sq"],
                        "rel_err_reduction": 1 - tot["rel_imp"] / tot["rel_drop"],
                        "frac_head_positions_impute_better": tot["imp_better"] / tot["n"],
                        "prefix_token_read_frac": sum(L["read_frac_sum"] for P in pr for L in P.values())
                        / sum(L["read_frac_n"] for P in pr for L in P.values())}
                    points.append({"model": slug, "ctx": ctx, "grouping": g, "budget": bud,
                                   "x_rel_err_reduction": row["probe"]["rel_err_reduction"],
                                   "x_sq_err_reduction": row["probe"]["sq_err_reduction"],
                                   "y_nll_gain": -dnll, "y_gap_recovered": row["gap_recovered"]})
                rows[f"{int(round(bud * 100))}"] = row
            out["groups"][f"{slug}|{ctx}|{g}"] = rows
    def corr(pts):
        if len(pts) < 4:
            return None
        xs = [p["x_rel_err_reduction"] for p in pts]
        ys = [p["y_nll_gain"] for p in pts]
        x2 = [p["x_sq_err_reduction"] for p in pts]
        return {"n_configs": len(pts),
                "spearman_relerr_vs_nll_gain": spearman(xs, ys),
                "perm_p_relerr": spearman_perm_p(xs, ys),
                "spearman_sqerr_vs_nll_gain": spearman(x2, ys),
                "perm_p_sqerr": spearman_perm_p(x2, ys)}
    if len(points) >= 4:
        out["correlation"] = {
            "y": "nll gain = nll(drop) - nll(impute), token-weighted over docs",
            "x": "per-head error reduction 1 - err(impute)/err(drop) from the probe",
            "points": points, "all": corr(points),
            "block_only": corr([p for p in points if p["grouping"] == "block"]),
            "kmeans_only": corr([p for p in points if p["grouping"] == "kmeans"]),
            "excluding_smollm2_kmeans": corr([p for p in points if not (
                p["grouping"] == "kmeans" and "SmolLM2" in p["model"])])}
    nfiles = {f.name: f for f in sorted(OUT.glob("needle_*.json"))}
    nfiles.update({f.name: f for f in sorted(OUT2.glob("needle_*.json"))})
    for f in nfiles.values():
        d = json.loads(f.read_text())
        cfgs = d["meta"]["config"]["configs"]
        slug = rc.model_slug(d["meta"]["config"]["model"])
        ctx = d["meta"]["config"]["ctx"]
        per = []
        for t in range(d["meta"]["config"]["trials"]):
            hits = sorted((OUT / "cache").glob(f"needle_{slug}_{ctx}_t{t:03d}_*.json"))
            per.append(json.loads(hits[-1].read_text()))
        rows = {}
        for name, m, b in cfgs:
            if m != "impute":
                continue
            dn = f"drop@{name.split('@')[1]}"
            bb = sum(r["res"][name]["ok"] and not r["res"][dn]["ok"] for r in per)
            cc = sum(r["res"][dn]["ok"] and not r["res"][name]["ok"] for r in per)
            rows[name.split("@")[1]] = {
                "n_trials": len(per), "acc_drop": sum(r["res"][dn]["ok"] for r in per) / len(per),
                "acc_impute": sum(r["res"][name]["ok"] for r in per) / len(per),
                "impute_only": bb, "drop_only": cc, "mcnemar_exact_p": mcnemar_exact(bb, cc)}
        out["needle_mcnemar"][f"{slug}|{ctx}"] = rows
    out["bootstrap"] = "paired over documents, 10000 resamples, seed 0, percentile 95% CI"
    (OUT2 / "report.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "correlation"}, indent=1)[:6000])
    if out["correlation"]:
        print(json.dumps({k: v for k, v in out["correlation"].items() if k != "points"}, indent=1))


def cfg_key(**kw) -> str:
    return hashlib.sha1(json.dumps(kw, sort_keys=True).encode()).hexdigest()[:12]


def env_meta(t0, load0):
    try:
        gov = pathlib.Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        gov = None
    import transformers
    return {"wall_clock_sec": round(time.perf_counter() - t0, 1),
            "peak_rss_mb": round(rc.peak_rss_mb(), 1),
            "peak_vram_mb": round(rc.peak_vram_mb(), 1),
            "load_before": load0, "load_after": os.getloadavg(), "cpu_governor": gov,
            "gpu": torch.cuda.get_device_name(0), "git_commit": rc.git_commit(),
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "transformers": transformers.__version__}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--task", choices=["ppl", "needle", "smoke", "ppl2", "report"], default="ppl")
    ap.add_argument("--grouping", choices=["block", "kmeans"], default="block")
    ap.add_argument("--load-8bit", action="store_true", help="bitsandbytes LLM.int8 weights")
    ap.add_argument("--out2", action="store_true",
                    help="write the needle summary to results/sparse_eval_v2 (trial caches stay shared)")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--docs", type=int, default=8)
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--depths", default="0.1,0.3,0.5,0.7,0.9")
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--methods", default="drop,impute,mass_only")
    ap.add_argument("--budgets", default="0.05,0.10,0.20,0.40")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.task == "report":
        return report()
    t0 = time.perf_counter()
    load0 = os.getloadavg()
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    register()
    slug = rc.model_slug(args.model)
    cache_dir = OUT / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    budgets = [float(b) for b in args.budgets.split(",")]
    configs = [("full", "full", 1.0)] + [
        (f"{m}@{int(round(b * 100))}", m, b) for m in args.methods.split(",") for b in budgets]

    tok = ca.AutoTokenizer.from_pretrained(args.model)
    if args.load_8bit:
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation="taugap_sparse",
            quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map="cuda").eval()
    else:
        model = ca._load_model(args.model, torch.bfloat16, "taugap_sparse").to("cuda").eval()
    base = dict(model=args.model, code=CODE_VERSION, seed=args.seed, block=BLOCK,
                local_blocks=LOCAL_BLOCKS, sink=1)
    if args.load_8bit:
        base["weights"] = "bnb-int8"
    CFG["grouping"] = args.grouping

    if args.task == "ppl2":
        return ppl2(args, model, tok, base, slug, budgets, t0, load0)

    if args.task == "smoke":
        tag, ids = fineweb_docs(tok, args.ctx, 1)[0]
        smoke_out = OUT if (args.grouping == "block" and not args.load_8bit) else OUT2
        out = {}
        model.set_attn_implementation("sdpa")
        out["stock_sdpa"] = doc_nll(model, ids)
        model.set_attn_implementation("taugap_sparse")
        for name, method, b in [("full", "full", 1.0), ("impute@100", "impute", 1.0),
                                ("drop@100", "drop", 1.0), ("impute@10", "impute", 0.1),
                                ("drop@10", "drop", 0.1), ("mass_only@10", "mass_only", 0.1)]:
            CFG.update(method=method, budget=b, sparse_start=len(ids) // 2)
            out[name] = doc_nll(model, ids)
        res = {k: {"nll_sum": v[0], "n": v[1], "ppl": math.exp(v[0] / v[1])} for k, v in out.items()}
        res["meta"] = {"config": {**base, "ctx": args.ctx, "doc": tag, "grouping": args.grouping},
                       **env_meta(t0, load0)}
        print(json.dumps(res, indent=1))
        sfx = "" if smoke_out is OUT else f"_{args.grouping}"
        smoke_out.mkdir(parents=True, exist_ok=True)
        (smoke_out / f"smoke_{slug}_{args.ctx}{sfx}.json").write_text(json.dumps(res, indent=1) + "\n")
        return

    if args.task == "ppl":
        docs = fineweb_docs(tok, args.ctx, args.docs)
        assert len(docs) == args.docs, f"only {len(docs)} docs with >= {args.ctx} tokens"
        table = {}
        for name, method, b in configs:
            key = cfg_key(**base, task="ppl", ctx=args.ctx, method=method, budget=b,
                          docs=[t for t, _ in docs])
            f = cache_dir / f"ppl_{slug}_{args.ctx}_{name.replace('@', '_')}_{key}.json"
            if f.exists():
                r = json.loads(f.read_text())
                print(name, "cached", round(r["ppl"], 4), flush=True)
            else:
                tc = time.perf_counter()
                per = []
                for tag, ids in docs:
                    CFG.update(method=method, budget=b, sparse_start=len(ids) // 2)
                    s, n = doc_nll(model, ids)
                    per.append({"doc": tag, "nll_sum": s, "n": n})
                S = sum(p["nll_sum"] for p in per)
                N = sum(p["n"] for p in per)
                r = {"name": name, "method": method, "budget": b, "ppl": math.exp(S / N),
                     "nll": S / N, "tokens": N, "per_doc": per,
                     "sec": round(time.perf_counter() - tc, 1)}
                f.write_text(json.dumps(r, indent=1) + "\n")
                print(name, round(r["ppl"], 4), r["sec"], "s", flush=True)
            table[name] = r
        full = table["full"]["nll"]
        summary = {}
        for name, r in table.items():
            row = {"ppl": r["ppl"], "nll": r["nll"], "dnll_vs_full": r["nll"] - full}
            if name.startswith("impute@") or name.startswith("mass_only@"):
                d = table["drop@" + name.split("@")[1]]["nll"] - full
                row["gap_recovered_vs_drop"] = (1 - (r["nll"] - full) / d) if d > 0 else None
            summary[name] = row
        res = {"summary": summary,
               "meta": {"config": {**base, "task": "ppl", "ctx": args.ctx,
                                   "docs": [t for t, _ in docs], "configs": configs,
                                   "data": "experiments/results/impute/fineweb_edu_long.jsonl"},
                        "protocol": __doc__.split("Protocol (what is approximated):")[1].strip(),
                        **env_meta(t0, load0)}}
        p = OUT / f"ppl_{slug}_{args.ctx}.json"
        p.write_text(json.dumps(res, indent=1) + "\n")
        print("wrote", p.name, res["meta"]["wall_clock_sec"], "s")
        return

    # needle
    depths = [float(x) for x in args.depths.split(",")]
    trials = needle_prompts(tok, args.ctx, args.trials, depths, args.seed)
    per = []
    for tr in trials:
        key = cfg_key(**base, task="needle", ctx=args.ctx, trial=tr["trial"],
                      passkey=tr["passkey"], depth=tr["depth"], configs=configs,
                      max_new=args.max_new, needle=NEEDLE_VERSION)
        f = cache_dir / f"needle_{slug}_{args.ctx}_t{tr['trial']:03d}_{key}.json"
        if f.exists():
            r = json.loads(f.read_text())
        else:
            r = {"trial": tr["trial"], "depth": tr["depth"], "passkey": tr["passkey"],
                 "len": len(tr["hay"]) + len(tr["suffix"]),
                 "res": needle_run(model, tok, tr, configs, args.max_new)}
            f.write_text(json.dumps(r, indent=1) + "\n")
        per.append(r)
        print(tr["trial"], tr["depth"], {k: int(v["ok"]) for k, v in r["res"].items()}, flush=True)
    summary = {}
    for name, _, _ in configs:
        oks = [r["res"][name]["ok"] for r in per]
        summary[name] = {"acc": sum(oks) / len(oks), "correct": sum(oks), "n": len(oks),
                         "by_depth": {str(d): sum(r["res"][name]["ok"] for r in per if r["depth"] == d)
                                      / max(1, sum(1 for r in per if r["depth"] == d)) for d in depths}}
    res = {"summary": summary,
           "meta": {"config": {**base, "task": "needle", "ctx": args.ctx, "trials": args.trials,
                               "depths": depths, "max_new": args.max_new, "configs": configs,
                               "lengths": [r["len"] for r in per]},
                    "protocol": __doc__.split("Protocol (what is approximated):")[1].strip(),
                    **env_meta(t0, load0)}}
    p = (OUT2 if args.out2 else OUT) / f"needle_{slug}_{args.ctx}.json"
    p.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", p.name, res["meta"]["wall_clock_sec"], "s")


if __name__ == "__main__":
    main()

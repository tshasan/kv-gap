#!/usr/bin/env python3
"""Centroid imputation versus drop (renormalized sparse) on real Qwen2.5 KV.

Offline replay on post-RoPE Q/K/V captured with ``rope_collector`` hooks (no
attention matrix is requested from the model).  For every layer, every query
head and the last ``--n-query`` decode positions of each prompt:

* the prefix ``[0, L - n_query)`` is split into groups (contiguous blocks of 32
  or 64 tokens, or k-means clusters of mean size 32 per KV head);
* the tail ``[L - n_query, t]`` (the decode window) is always read exactly;
* groups are read greedily by the ball log-mass upper bound
  ``log m_j + <q,c_j>/tau + ||q|| rho_j / tau`` (``stop_attention`` routing
  ``mass_bound``) until a budget of B% of the prefix groups is read.

Methods compared against exact attention (``tau = sqrt(d)``):

``drop``       renormalized sparse softmax over the read tokens;
``impute``     unread group j contributes mass ``m_j exp(<q,c_j>/tau)`` and value
               ``vbar_j`` (Lean ``imputed``);
``mass_only``  ablation: imputed mass in the normalizer, unread value 0
               (sparse values);
``oracle_mass`` ablation: exact unread group mass, value ``vbar_j``.

Certificates (Lean statements in TauGap):
  drop   TV = U/(Z_S+U) exactly (AdaptiveFetch); certified by the ball bound
         ``U_ub/(Z_S+U_ub)``.
  impute ``imputed_tv_le_tanh``: TV <= tanh(||q|| r / (2 tau)) and
         ``imputed_tv_le_mass``: TV <= (e^a-1) U_c / (Z_S + e^-a U_c),
         a = ||q|| r / tau, r = max unread radius.  Token-level TV.
Price window (``price_window_nonempty_iff_log``): s = 2||q||rho/tau versus
log(1/windowRoot k) ~ log(k-1) + log(phi).

Results are cached per prompt under ``experiments/results/impute/cache``.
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
import subprocess
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import collect_attention as ca  # noqa: E402
import rope_collector as rc  # noqa: E402

CODE_VERSION = "impute_vs_drop-v1"
METHODS = ("drop", "impute", "mass_only", "oracle_mass")
# per-record metric columns
COLS = (
    ["rel_" + m for m in METHODS]
    + ["tvb_drop", "tvb_impute", "tvb_oracle_mass", "tvt_impute"]
    + ["cert_drop", "cert_tanh", "cert_mass", "read_mass_frac"]
)


def window_root(k: int) -> float:
    return 2.0 / ((k - 1) + math.sqrt((k - 1) * (5 * k - 9)))


# ---------------------------------------------------------------------------
# Prompts


def build_prompts(tok, args) -> list[tuple[str, list[int]]]:
    out = []
    rng = random.Random(args.seed)  # same stream as collect_attention seed 0
    for i in range(args.passkey_prompts):
        passkey = f"{rng.randrange(10**5):05d}"
        text = ca.make_passkey_prompt(tok, args.max_tokens, rng, passkey)
        out.append((f"passkey_{i:03d}", tok(text)["input_ids"]))
    path = HERE / "results/impute/fineweb_edu_long.jsonl"
    if args.text_prompts:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows[: args.text_prompts]:
            ids = tok(row["text"], add_special_tokens=False)["input_ids"]
            if len(ids) < args.max_tokens:
                continue
            tag = "".join(ch for ch in row["id"] if ch.isalnum())[-8:]
            out.append((f"fineweb_{tag}", ids[: args.max_tokens]))
    return out


# ---------------------------------------------------------------------------
# Groups


def kmeans_labels(keys: torch.Tensor, k: int, iters: int, seed: int) -> torch.Tensor:
    """Lloyd k-means on one KV head's prefix keys; deterministic init."""
    n = keys.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(n, generator=g)[:k].to(keys.device)
    cen = keys[idx].clone()
    for _ in range(iters):
        d2 = torch.cdist(keys, cen)
        lab = d2.argmin(1)
        oh = torch.nn.functional.one_hot(lab, k).to(keys.dtype)
        cnt = oh.sum(0)
        new = (oh.T @ keys) / cnt.clamp_min(1)[:, None]
        cen = torch.where(cnt[:, None] > 0, new, cen)
    return torch.cdist(keys, cen).argmin(1)


def group_labels(mode: str, kp: torch.Tensor, seed: int) -> tuple[torch.Tensor, int]:
    """Labels [KV, P] and group count G."""
    kv, p, _ = kp.shape
    if mode.startswith("block"):
        size = int(mode[5:])
        lab = (torch.arange(p, device=kp.device) // size).expand(kv, p)
        return lab.contiguous(), int(math.ceil(p / size))
    size = int(mode[6:])
    k = int(math.ceil(p / size))
    lab = torch.stack([kmeans_labels(kp[h].float(), k, 10, seed + h).to(torch.long)
                       for h in range(kv)])
    return lab, k


# ---------------------------------------------------------------------------
# Core replay for one layer and one group mode


def replay_layer(q, kp, vp, kt, vt, labels, G, kvmap, budgets):
    """q [H,Qn,d], kp/vp [KV,P,d], kt/vt [KV,Qn,d] (tail), labels [KV,P].

    Returns (records [len(budgets), H, Qn, len(COLS)], s_stats [H,Qn,4]).
    All arithmetic in float64.
    """
    H, Qn, d = q.shape
    tau = math.sqrt(d)
    A = torch.nn.functional.one_hot(labels, G).double()            # [KV,P,G]
    cnt = A.sum(1)                                                  # [KV,G]
    valid = cnt > 0
    cen = (A.transpose(1, 2) @ kp) / cnt.clamp_min(1)[..., None]   # [KV,G,d]
    vbar = (A.transpose(1, 2) @ vp) / cnt.clamp_min(1)[..., None]
    dist = (kp - torch.gather(cen, 1, labels[..., None].expand(-1, -1, d))).norm(dim=-1)
    rho = torch.zeros_like(cnt).scatter_reduce(1, labels, dist, "amax", include_self=True)
    # expand to query heads
    A, cnt, valid, cen, vbar, rho = (x[kvmap] for x in (A, cnt, valid, cen, vbar, rho))
    kp, vp, kt, vt, lab = kp[kvmap], vp[kvmap], kt[kvmap], vt[kvmap], labels[kvmap]

    qn = q.norm(dim=-1)                                             # [H,Qn]
    s = q @ kp.transpose(1, 2) / tau                                # [H,Qn,P]
    st = q @ kt.transpose(1, 2) / tau                               # [H,Qn,Qn]
    causal = torch.tril(torch.ones(Qn, Qn, dtype=torch.bool, device=q.device))
    st = st.masked_fill(~causal, -math.inf)
    mx = torch.maximum(s.amax(-1), st.amax(-1))[..., None]
    e = torch.exp(s - mx)
    et = torch.exp(st - mx)
    M = e @ A                                                       # [H,Qn,G] exact group mass
    Zt = et.sum(-1)
    Z = M.sum(-1) + Zt
    num_full = e @ vp + et @ vt
    o = num_full / Z[..., None]
    onorm = o.norm(dim=-1).clamp_min(1e-30)

    qc = q @ cen.transpose(1, 2) / tau                              # [H,Qn,G]
    logcnt = torch.log(cnt.clamp_min(1))[:, None, :]
    ub = logcnt + qc + qn[..., None] * rho[:, None, :] / tau
    ub = ub.masked_fill(~valid[:, None, :], -math.inf)
    ecen = torch.exp(qc - mx).masked_fill(~valid[:, None, :], 0.0)  # per-token imputed weight
    Mc = cnt[:, None, :] * ecen                                     # imputed group mass
    Mub = torch.exp(ub - mx)
    order = torch.argsort(ub, dim=-1, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(-1, order, torch.arange(G, device=q.device).expand_as(order))
    nvalid = valid.sum(-1)                                          # [H]
    ecen_tok = torch.gather(ecen, 2, lab[:, None, :].expand(-1, Qn, -1))  # [H,Qn,P]

    # price-window statistic (all groups, no budget dependence)
    rho_v = rho.masked_fill(~valid, 0.0)
    rho_max = rho_v.amax(-1)
    rho_med = torch.stack([rho[h][valid[h]].median() for h in range(H)])
    thr = torch.tensor([math.log(1.0 / window_root(int(k))) for k in nvalid.tolist()],
                       dtype=q.dtype, device=q.device)
    s_max = 2 * qn * rho_max[:, None] / tau
    s_med = 2 * qn * rho_med[:, None] / tau
    sstats = torch.stack([s_max, s_med, thr[:, None].expand_as(s_max),
                          qn], dim=-1)

    recs = []
    for b in budgets:
        nb = torch.clamp(torch.ceil(b * nvalid.double()).long(), min=1)  # [H]
        read = (rank < nb[:, None, None]) & valid[:, None, :]
        unread = (~read) & valid[:, None, :]
        rf, uf = read.double(), unread.double()
        tok_read = torch.gather(read, 2, lab[:, None, :].expand(-1, Qn, -1)).double()
        ZS = (M * rf).sum(-1) + Zt
        U = (M * uf).sum(-1)
        Uc = (Mc * uf).sum(-1)
        Uub = (Mub * uf).sum(-1)
        numS = (e * tok_read) @ vp + et @ vt
        num_imp = numS + (Mc * uf) @ vbar
        num_om = numS + (M * uf) @ vbar
        outs = {
            "drop": numS / ZS[..., None],
            "impute": num_imp / (ZS + Uc)[..., None],
            "mass_only": numS / (ZS + Uc)[..., None],
            "oracle_mass": num_om / (ZS + U)[..., None],
        }
        cols = [((outs[m] - o).norm(dim=-1) / onorm) for m in METHODS]
        Zi = ZS + Uc
        tvb_drop = U / Z
        tvb_imp = 0.5 * (ZS * (1 / Z - 1 / Zi).abs()
                         + ((M / Z[..., None] - Mc / Zi[..., None]).abs() * uf).sum(-1))
        tvb_om = torch.zeros_like(U)  # exact group masses: block-level TV is 0
        tvt_imp = 0.5 * (ZS * (1 / Z - 1 / Zi).abs()
                         + ((e / Z[..., None] - ecen_tok / Zi[..., None]).abs()
                            * (1 - tok_read)).sum(-1))
        cert_drop = Uub / (ZS + Uub)
        r = (rho[:, None, :] * uf).amax(-1)
        a = qn * r / tau
        cert_tanh = torch.tanh(a / 2)
        a_c = a.clamp(max=700.0)
        cert_mass = (torch.expm1(a_c) * Uc / (ZS + torch.exp(-a_c) * Uc)).clamp(max=1.0)
        cert_mass = torch.where(Uc > 0, cert_mass, torch.zeros_like(cert_mass))
        cols += [tvb_drop, tvb_imp, tvb_om, tvt_imp, cert_drop, cert_tanh, cert_mass, ZS / Z]
        recs.append(torch.stack(cols, dim=-1))
    return torch.stack(recs), sstats


# ---------------------------------------------------------------------------


def config_key(args, prompt_id: str) -> str:
    cfg = dict(model=args.model, L=args.max_tokens, nq=args.n_query, modes=args.modes,
               budgets=args.budgets, seed=args.seed, dtype=args.dtype, prompt=prompt_id,
               code=CODE_VERSION)
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def process_prompt(model, ids, args, layers_idx, budgets, modes):
    dev = "cuda"
    input_ids = torch.tensor([ids], device=dev)
    L = input_ids.shape[1]
    nq = args.n_query
    P = L - nq
    layers, _ = rc.resolve_layers(model)
    captured = rc.capture_layer_inputs(model, layers_idx, input_ids, None)
    out = {m: [] for m in modes}
    sst = {m: [] for m in modes}
    for li in layers_idx:
        attn = layers[li].self_attn
        hs, pe = captured.pop(li)
        with torch.inference_mode():
            q, k, v = rc.project_rope_qkv(attn, hs, pe)
        q, k, v = q[0].double(), k[0].double(), v[0].double()
        H, KV = q.shape[0], k.shape[0]
        kvmap = torch.arange(H, device=dev) // (H // KV)
        qq = q[:, P:, :]
        kp, vp, kt, vt = k[:, :P], v[:, :P], k[:, P:], v[:, P:]
        for m in modes:
            lab, G = group_labels(m, kp, args.seed + 1000 * li)
            with torch.inference_mode():
                rec, ss = replay_layer(qq, kp, vp, kt, vt, lab, G, kvmap, budgets)
            out[m].append(rec.float().cpu().numpy())
            sst[m].append(ss.float().cpu().numpy())
    # [budget, layer, H, Qn, C]
    return ({m: np.stack(out[m], axis=1) for m in modes},
            {m: np.stack(sst[m], axis=0) for m in modes}, L)


def summarize(recs: dict, sstats: dict, budgets, modes) -> dict:
    res = {"headline": {}, "per_layer": {}, "certificates": {}, "certifiability": {}}
    c = {name: i for i, name in enumerate(COLS)}
    for m in modes:
        R = recs[m]  # [prompts, budget, layer, H, Qn, C]
        for bi, b in enumerate(budgets):
            X = R[:, bi].reshape(-1, len(COLS)).astype(np.float64)
            key = f"{m}/B={int(round(b * 100))}%"
            row = {}
            for col in COLS:
                x = X[:, c[col]]
                row[col] = {"mean": float(x.mean()), "median": float(np.median(x)),
                            "p90": float(np.quantile(x, 0.9)), "p99": float(np.quantile(x, 0.99))}
            rd, ri = X[:, c["rel_drop"]], X[:, c["rel_impute"]]
            row["impute_beats_drop_rel_frac"] = float((ri < rd).mean())
            row["mean_rel_ratio_impute_over_drop"] = float(ri.mean() / rd.mean())
            row["median_per_record_ratio"] = float(np.median(ri / np.maximum(rd, 1e-30)))
            tb_d, tb_i = X[:, c["tvb_drop"]], X[:, c["tvb_impute"]]
            row["impute_beats_drop_tvb_frac"] = float((tb_i < tb_d).mean())
            res["headline"][key] = row
            per_layer = R[:, bi].transpose(1, 0, 2, 3, 4).reshape(R.shape[2], -1, len(COLS))
            res["per_layer"][key] = {
                "rel_drop": per_layer[..., c["rel_drop"]].mean(1).round(5).tolist(),
                "rel_impute": per_layer[..., c["rel_impute"]].mean(1).round(5).tolist(),
            }
            tvd = X[:, c["tvb_drop"]]  # == token-level drop TV
            tvi = X[:, c["tvt_impute"]]
            cd, ct, cm = X[:, c["cert_drop"]], X[:, c["cert_tanh"]], X[:, c["cert_mass"]]
            ci = np.minimum(ct, cm)
            tol = 1e-9
            res["certificates"][key] = {
                "drop_holds": float((tvd <= cd + tol).mean()),
                "drop_tight_median": float(np.median(tvd / np.maximum(cd, 1e-300))),
                "drop_cert_median": float(np.median(cd)),
                "drop_cert_le_0.1": float((cd <= 0.1).mean()),
                "drop_cert_lt_0.5": float((cd < 0.5).mean()),
                "impute_cert_lt_0.5": float((ci < 0.5).mean()),
                "drop_cert_p10": float(np.quantile(cd, 0.1)),
                "impute_cert_p10": float(np.quantile(ci, 0.1)),
                "tanh_holds": float((tvi <= ct + tol).mean()),
                "mass_holds": float((tvi <= cm + tol).mean()),
                "impute_tight_median": float(np.median(tvi / np.maximum(ci, 1e-300))),
                "impute_cert_median": float(np.median(ci)),
                "tanh_median": float(np.median(ct)),
                "mass_median": float(np.median(cm)),
                "impute_cert_le_0.1": float((ci <= 0.1).mean()),
                "impute_cert_lt_drop_cert": float((ci < cd).mean()),
                "tanh_nonvacuous(<0.99)": float((ct < 0.99).mean()),
            }
        S = sstats[m]  # [prompts, layer, H, Qn, 4]
        smax, smed, thr = S[..., 0], S[..., 1], S[..., 2]
        inwin_max = smax > thr
        inwin_med = smed > thr
        res["certifiability"][m] = {
            "one_over_window_root_median": float(np.median(np.exp(thr))),
            "threshold_log1_over_root": float(np.median(thr)),
            "s_max_median": float(np.median(smax)),
            "s_med_median": float(np.median(smed)),
            "s_med_p01": float(np.quantile(smed, 0.01)),
            "qnorm_median": float(np.median(S[..., 3])),
            "frac_in_window_rho_max": float(inwin_max.mean()),
            "frac_in_window_rho_median": float(inwin_med.mean()),
            "per_head_frac_rho_median": {
                "min": float(inwin_med.mean(axis=(0, 3)).min()),
                "median": float(np.median(inwin_med.mean(axis=(0, 3)))),
                "max": float(inwin_med.mean(axis=(0, 3)).max()),
                "frac_heads_all_in_window": float((inwin_med.mean(axis=(0, 3)) == 1).mean()),
            },
            "per_layer_frac_rho_median": inwin_med.mean(axis=(0, 2, 3)).round(4).tolist(),
        }
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--n-query", type=int, default=64)
    ap.add_argument("--passkey-prompts", type=int, default=4)
    ap.add_argument("--text-prompts", type=int, default=4)
    ap.add_argument("--modes", default="block32,block64,kmeans32")
    ap.add_argument("--budgets", default="0.05,0.10,0.20,0.40")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--max-layers", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "results/impute/impute_vs_drop_qwen25.json"))
    args = ap.parse_args()
    t0 = time.perf_counter()
    load_before = os.getloadavg()
    torch.cuda.reset_peak_memory_stats()
    budgets = [float(x) for x in args.budgets.split(",")]
    modes = args.modes.split(",")
    tok = ca.AutoTokenizer.from_pretrained(args.model)
    model = ca._load_model(args.model, torch.bfloat16, "sdpa").to("cuda").eval()
    n_layers = model.config.num_hidden_layers
    layers_idx = list(range(args.max_layers or n_layers))
    prompts = build_prompts(tok, args)
    cache = HERE / "results/impute/cache"
    cache.mkdir(parents=True, exist_ok=True)
    all_recs = {m: [] for m in modes}
    all_ss = {m: [] for m in modes}
    meta_prompts = []
    for pid, ids in prompts:
        key = config_key(args, pid) + (f"_L{len(layers_idx)}" if args.max_layers else "")
        f = cache / f"{pid}_{key}.npz"
        tp = time.perf_counter()
        if f.exists():
            z = np.load(f)
            recs = {m: z["rec_" + m] for m in modes}
            ss = {m: z["ss_" + m] for m in modes}
            L, cached = int(z["L"]), True
        else:
            recs, ss, L = process_prompt(model, ids, args, layers_idx, budgets, modes)
            np.savez_compressed(f, L=L, **{"rec_" + m: recs[m] for m in modes},
                                **{"ss_" + m: ss[m] for m in modes})
            cached = False
        for m in modes:
            all_recs[m].append(recs[m])
            all_ss[m].append(ss[m])
        meta_prompts.append({"prompt": pid, "seq_len": L, "cached": cached,
                             "sec": round(time.perf_counter() - tp, 2), "file": f.name})
        print(pid, L, "cached" if cached else "computed",
              round(time.perf_counter() - tp, 1), "s", flush=True)
    recs = {m: np.stack(all_recs[m]) for m in modes}
    ss = {m: np.stack(all_ss[m]) for m in modes}
    res = summarize(recs, ss, budgets, modes)
    try:
        gov = pathlib.Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        gov = None
    res["meta"] = {
        "code_version": CODE_VERSION, "git_commit": rc.git_commit(), "args": vars(args),
        "columns": COLS, "prompts": meta_prompts, "n_layers": len(layers_idx),
        "n_heads": model.config.num_attention_heads,
        "n_kv_heads": model.config.num_key_value_heads,
        "head_dim": model.config.hidden_size // model.config.num_attention_heads,
        "tau": "sqrt(head_dim)",
        "protocol": ("prefix [0,L-n_query) grouped; decode tail always read exactly; "
                     "budget = fraction of prefix groups read, greedy by ball log-mass UB; "
                     "replay in float64 on bf16-projected post-RoPE q/k/v"),
        "perplexity": "skipped: no hookable attention-replacement path in existing code",
        "wall_clock_sec": round(time.perf_counter() - t0, 1),
        "peak_rss_mb": rc.peak_rss_mb(),
        "peak_vram_mb": rc.peak_vram_mb(),
        "load_before": load_before, "load_after": os.getloadavg(),
        "cpu_governor": gov, "gpu": torch.cuda.get_device_name(0),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": ca.transformers.__version__ if hasattr(ca, "transformers")
                     else __import__("transformers").__version__, "numpy": np.__version__},
    }
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", args.out, res["meta"]["wall_clock_sec"], "s")


if __name__ == "__main__":
    main()

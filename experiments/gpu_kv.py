#!/usr/bin/env python3
"""Optional torch/GPU clustering for the replay.

`certified_kv.py` stays dependency-free.  This module mirrors its
farthest-first + Lloyd clustering on a torch device, then returns the same
`CertifiedKVCache` structure.  It is used only when `replay_metrics.py` is run
with `--device cuda` (or `--device mps`).

The GPU path uses float32; the CPU reference uses Python floats.  Ties and
rounding can differ slightly, so report which path produced a result.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Sequence

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import certified_kv as CK


def compress_torch(
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    budget: int,
    *,
    device: str = "cuda",
    refine_steps: int = 2,
    value_mode: str = "mean",
) -> CK.CertifiedKVCache:
    import torch

    if not keys or not values:
        raise ValueError("keys and values must be nonempty")
    if len(keys) != len(values):
        raise ValueError("keys and values must have the same length")
    if budget <= 0:
        raise ValueError("budget must be positive")

    dim_k = len(keys[0])
    dim_v = len(values[0])
    ks = [CK._check_vector(k, dim_k, "key") for k in keys]
    vs = [CK._check_vector(v, dim_v, "value") for v in values]
    budget = min(budget, len(ks))

    with torch.no_grad():
        K = torch.tensor(ks, dtype=torch.float32, device=device)
        V = torch.tensor(vs, dtype=torch.float32, device=device)
        n = K.shape[0]

        # Farthest-first initialization, matching certified_kv._farthest_first_centers.
        first = int(torch.argmax(torch.linalg.vector_norm(K, dim=1)).item())
        chosen = [first]
        centers = K[first:first + 1].clone()
        min_dist = torch.cdist(K, K[first:first + 1]).squeeze(1)
        while len(chosen) < budget:
            min_dist[chosen] = -1.0
            idx = int(torch.argmax(min_dist).item())
            chosen.append(idx)
            centers = torch.cat([centers, K[idx:idx + 1]], dim=0)
            new_dist = torch.cdist(K, K[idx:idx + 1]).squeeze(1)
            min_dist = torch.minimum(min_dist, new_dist)

        labels = torch.argmin(torch.cdist(K, centers), dim=1)
        for _ in range(max(0, refine_steps)):
            new_centers = []
            for j in range(centers.shape[0]):
                idx = (labels == j).nonzero(as_tuple=False).flatten()
                if idx.numel() > 0:
                    new_centers.append(K[idx].mean(dim=0))
                else:
                    new_centers.append(centers[j])
            new_centers_t = torch.stack(new_centers, dim=0)
            new_labels = torch.argmin(torch.cdist(K, new_centers_t), dim=1)
            same = bool(torch.equal(new_labels, labels))
            centers, labels = new_centers_t, new_labels
            if same:
                break

        clusters: list[CK.Cluster] = []
        for j in range(centers.shape[0]):
            idx = (labels == j).nonzero(as_tuple=False).flatten()
            if idx.numel() == 0:
                continue
            rep_key = K[idx].mean(dim=0)
            rep_value = V[idx].mean(dim=0)
            key_radius = float(torch.cdist(K[idx], rep_key.view(1, -1)).max().item())
            value_radius = float(torch.cdist(V[idx], rep_value.view(1, -1)).max().item())
            members = tuple(int(i) for i in idx.tolist())
            clusters.append(CK.Cluster(
                tuple(float(x) for x in rep_key.tolist()),
                tuple(float(x) for x in rep_value.tolist()),
                len(members),
                key_radius,
                value_radius,
                members,
            ))

    return CK.CertifiedKVCache(
        clusters=clusters,
        cold_keys=[tuple(k) for k in ks],
        cold_values=[tuple(v) for v in vs],
        value_mode=value_mode,
    )

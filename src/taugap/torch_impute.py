"""Batched PyTorch versions of `impute` and the renormalized sparse output.

Shapes (leading batch dims ``...`` broadcast between arguments):

* ``q``            [..., d]       queries
* ``K``, ``V``     [..., n, d], [..., n, dv]   fetched keys and values
* ``centroids``    [..., b, d]    mean key of each unread block
* ``counts``       [..., b]       tokens per unread block (0 removes the block)
* ``value_means``  [..., b, dv]   mean value of each unread block

`impute_torch` gives unread block j the mass ``count_j * exp(<q, c_j>/tau)``
and the value ``value_means_j`` (Lean ``TauGap.Imputation.imputed``).
`drop_torch` is softmax over the fetched tokens only. Both work in log space:
block logits are ``<q, c_j>/tau + log count_j`` and one softmax runs over the
fetched and block logits together, so no exponential overflows.
"""
from __future__ import annotations

import torch

__all__ = ["drop_torch", "impute_torch"]


def _scores(q: torch.Tensor, X: torch.Tensor, tau: float) -> torch.Tensor:
    """<q, x_i>/tau for each row of X: [..., d] x [..., n, d] -> [..., n]."""
    return (X @ q.unsqueeze(-1)).squeeze(-1) / tau


def drop_torch(q, K, V, tau, fetched_mask=None):
    """Renormalized sparse attention over the fetched tokens.

    ``fetched_mask`` [..., n] (bool, optional) marks the tokens that count.
    """
    s = _scores(q, K, tau)
    if fetched_mask is not None:
        s = s.masked_fill(~fetched_mask, float("-inf"))
    w = torch.softmax(s, dim=-1)
    return (w.unsqueeze(-2) @ V).squeeze(-2)


def impute_torch(q, K, V, centroids, counts, value_means, tau, fetched_mask=None):
    """Attention output with each unread block imputed by its centroid.

    Equal to the numpy `taugap.impute` on each batch element. ``K``/``V`` may
    have n = 0 fetched tokens and ``centroids`` may have b = 0 blocks, but not
    both.
    """
    s = _scores(q, K, tau)
    if fetched_mask is not None:
        s = s.masked_fill(~fetched_mask, float("-inf"))
    counts = torch.as_tensor(counts, dtype=s.dtype, device=s.device)
    c = _scores(q, centroids, tau) + torch.log(counts)  # log 0 = -inf drops the block
    batch = torch.broadcast_shapes(s.shape[:-1], c.shape[:-1])
    s = s.expand(*batch, s.shape[-1])
    c = c.expand(*batch, c.shape[-1])
    w = torch.softmax(torch.cat([s, c], dim=-1), dim=-1)
    n = s.shape[-1]
    out = (w[..., :n].unsqueeze(-2) @ V).squeeze(-2)
    return out + (w[..., n:].unsqueeze(-2) @ value_means).squeeze(-2)

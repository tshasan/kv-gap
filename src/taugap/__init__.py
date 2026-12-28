"""Numpy mirror of the TauGap Lean certificates, plus an optional PyTorch `impute`."""
from .certify import (
    BlockSummary,
    certifiable,
    imputation_certificate,
    impute,
    price_window,
    radius_threshold,
    sparse_certificate,
    window_root,
)

__all__ = [
    "BlockSummary",
    "certifiable",
    "drop_torch",
    "imputation_certificate",
    "impute",
    "impute_torch",
    "price_window",
    "radius_threshold",
    "sparse_certificate",
    "window_root",
]


def __getattr__(name):
    # torch is optional: import it only when the torch functions are used.
    if name in ("impute_torch", "drop_torch"):
        from . import torch_impute
        return getattr(torch_impute, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

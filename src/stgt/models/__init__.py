"""STGT and the baseline models."""

from __future__ import annotations

ARCHITECTURES = ("stgt", "gru", "stgcn", "gcngru")


def build_model(cfg):
    """Build a model from an ``STGTConfig`` according to ``cfg.arch``.

    ``gcngru`` is the T-GCN baseline in the paper.
    """
    from .baselines import GCNGRU, STGCN, GRUBaseline
    from .stgt import STGT

    builders = {"stgt": STGT, "gru": GRUBaseline, "stgcn": STGCN, "gcngru": GCNGRU}
    if cfg.arch not in builders:
        raise ValueError(f"Unknown architecture {cfg.arch!r}; choose from {ARCHITECTURES}")
    return builders[cfg.arch](cfg)

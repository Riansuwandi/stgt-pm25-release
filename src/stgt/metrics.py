"""Evaluation metrics and significance testing."""

from __future__ import annotations

from typing import Any

import numpy as np


def _masked(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray | None):
    """Keep only targets that come from valid observations."""
    if mask is None:
        mask = ~np.isnan(y_true)
    mask = mask.astype(bool) & ~np.isnan(y_true)
    return y_true[mask], y_pred[mask]


def mae(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean absolute error over valid targets."""
    t, p = _masked(y_true, y_pred, mask)
    return float(np.mean(np.abs(t - p))) if t.size else float("nan")


def rmse(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Root mean squared error over valid targets."""
    t, p = _masked(y_true, y_pred, mask)
    return float(np.sqrt(np.mean((t - p) ** 2))) if t.size else float("nan")


def per_horizon(
    y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray | None = None
) -> dict[str, list[float]]:
    """MAE and RMSE for each horizon. The last axis is the horizon."""
    n_h = y_true.shape[-1]
    out: dict[str, list[float]] = {"mae": [], "rmse": []}
    for h in range(n_h):
        m = None if mask is None else mask[..., h]
        out["mae"].append(mae(y_true[..., h], y_pred[..., h], m))
        out["rmse"].append(rmse(y_true[..., h], y_pred[..., h], m))
    return out


def macro_mae(
    y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray | None = None
) -> float:
    """Macro-MAE: the mean of the per-horizon MAE values."""
    return float(np.mean(per_horizon(y_true, y_pred, mask)["mae"]))


def paired_block_bootstrap(
    err_a: np.ndarray,
    err_b: np.ndarray,
    block_hours: int = 24,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Confidence interval of the error difference between two models.

    ``err_a`` and ``err_b`` are hourly absolute errors on the same paired
    samples. The series is split into consecutive blocks before resampling so
    temporal autocorrelation is preserved.
    """
    if err_a.shape != err_b.shape:
        raise ValueError("Both error series must have the same shape")
    diff = err_a - err_b
    n_blocks = int(np.ceil(len(diff) / block_hours))
    blocks = [diff[i * block_hours : (i + 1) * block_hours] for i in range(n_blocks)]

    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    for i in range(n_resamples):
        picked = rng.integers(0, n_blocks, size=n_blocks)
        means[i] = np.concatenate([blocks[j] for j in picked]).mean()

    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "significant": bool(lo > 0 or hi < 0),
    }


def bootstrap_macro_mae_diff(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    mask: np.ndarray,
    block_hours: int = 24,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired block bootstrap for the Macro-MAE difference of two models.

    Arrays have shape (S, N, H) with S hourly samples in time order. Both
    models are scored on the same ``mask``, the intersection of their valid
    targets, so a difference never comes from different target sets.

    Blocks of ``block_hours`` consecutive samples are resampled with
    replacement. In every resample, Macro-MAE is recomputed from the error sums
    and target counts per horizon (not a mean of per-sample means), so the
    point estimate equals the Macro-MAE definition exactly.
    A positive difference means model A is worse than model B.
    """
    if not (y_true.shape == pred_a.shape == pred_b.shape == mask.shape):
        raise ValueError("All arrays must share the same (S, N, H) shape")
    m = mask.astype(bool) & ~np.isnan(y_true)
    t = np.nan_to_num(y_true)
    sum_a = (np.abs(pred_a - t) * m).sum(axis=1)       # (S, H)
    sum_b = (np.abs(pred_b - t) * m).sum(axis=1)
    count = m.sum(axis=1).astype(np.float64)

    def macro(idx: np.ndarray) -> tuple[float, np.ndarray]:
        c = count[idx].sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            per_h = (sum_a[idx].sum(axis=0) - sum_b[idx].sum(axis=0)) / c
        return float(np.nanmean(per_h)), per_h

    n = len(y_true)
    full = np.arange(n)
    point, per_h = macro(full)
    n_blocks = int(np.ceil(n / block_hours))
    blocks = [full[i * block_hours : (i + 1) * block_hours] for i in range(n_blocks)]

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        picked = rng.integers(0, n_blocks, size=n_blocks)
        diffs[i] = macro(np.concatenate([blocks[j] for j in picked]))[0]

    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(diffs, [alpha, 1.0 - alpha])
    return {
        "macro_mae_diff": point,
        "mae_diff_per_horizon": [float(v) for v in per_h],
        "ci_low": float(lo),
        "ci_high": float(hi),
        "confidence": confidence,
        "block_hours": block_hours,
        "n_resamples": n_resamples,
        "n_targets": int(m.sum()),
        "significant": bool(lo > 0 or hi < 0),
    }

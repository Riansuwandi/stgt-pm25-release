"""Static graph construction.

Steps, in order:
haversine distance -> k geographic candidates within a distance threshold ->
RBF kernel -> Pearson correlation (train partition only) -> lambda weighting ->
score symmetrisation -> k-final selection within the candidate set ->
edge-set symmetrisation -> self loops -> frozen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

EARTH_RADIUS_KM = 6371.0088


def haversine_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Pairwise great-circle distance between stations in kilometres."""
    phi = np.radians(lat)[:, None]
    lam = np.radians(lon)[:, None]
    dphi = phi - phi.T
    dlam = lam - lam.T
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi) * np.cos(phi.T) * np.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def rbf_kernel(dist: np.ndarray, sigma_d: float) -> np.ndarray:
    """Convert distance into a geographic similarity score (RBF kernel)."""
    if sigma_d <= 0:
        raise ValueError("sigma_d must be positive")
    return np.exp(-(dist**2) / (sigma_d**2))


def resolve_sigma_d(dist: np.ndarray, spec: float | str) -> float:
    """Turn the sigma_d setting in the configuration into a number."""
    if isinstance(spec, (int, float)):
        return float(spec)
    if spec == "median":
        off_diag = dist[~np.eye(dist.shape[0], dtype=bool)]
        return float(np.median(off_diag))
    raise ValueError(f"Unrecognised sigma_d: {spec!r}")


def pearson_matrix(
    series: np.ndarray,
    min_overlap_ratio: float = 0.30,
    clip_negative: bool = True,
) -> np.ndarray:
    """Pearson correlation between PM2.5 time series.

    ``series`` has shape (n_hours, n_stations) with NaN at hours without an
    observation. Only valid values are used; pairs whose overlap is below the
    threshold get a score of zero because their correlation is unreliable.

    The input must come from the train partition and from original values, not
    imputed ones, to avoid information leakage.
    """
    n_hours, n_stations = series.shape
    valid = ~np.isnan(series)
    x = np.where(valid, series, 0.0)
    w = valid.astype(np.float64)

    count = w.T @ w                      # number of hours valid in both series
    sum_x = x.T @ w
    sum_y = w.T @ x
    sum_xy = x.T @ x
    sum_xx = (x**2).T @ w
    sum_yy = w.T @ (x**2)

    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sum_xy - (sum_x * sum_y) / count
        var_x = sum_xx - (sum_x**2) / count
        var_y = sum_yy - (sum_y**2) / count
        corr = cov / np.sqrt(var_x * var_y)

    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr[count < min_overlap_ratio * n_hours] = 0.0
    if clip_negative:
        corr = np.clip(corr, 0.0, 1.0)
    np.fill_diagonal(corr, 0.0)
    return corr


def combine(s_geo: np.ndarray, s_pm: np.ndarray, lam: float) -> np.ndarray:
    """Linear weighting of the two score components."""
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lambda must lie in [0, 1]")
    return lam * s_geo + (1.0 - lam) * s_pm


def symmetrize(w: np.ndarray) -> np.ndarray:
    """Average the scores of both directions."""
    return (w + w.T) / 2.0


def topk_mask(score: np.ndarray, k: int) -> np.ndarray:
    """Boolean mask of the k highest values per row (diagonal ignored).

    Entries equal to minus infinity are never selected, so a row with fewer
    than k finite entries yields fewer than k selections.
    """
    n = score.shape[0]
    k = min(k, n - 1)
    masked = score.copy()
    np.fill_diagonal(masked, -np.inf)
    idx = np.argpartition(-masked, kth=k - 1, axis=1)[:, :k]
    mask = np.zeros_like(score, dtype=bool)
    np.put_along_axis(mask, idx, True, axis=1)
    return mask & np.isfinite(masked)


def candidate_mask(
    dist: np.ndarray, k_candidate: int, max_edge_km: float | None
) -> np.ndarray:
    """Candidate neighbours of each node.

    The k nearest geographic neighbours whose distance does not exceed the
    maximum edge length. A node in a sparse area may have fewer than k
    candidates, or none; the shortfall is not filled from beyond the threshold.
    """
    near = np.where(np.isfinite(dist), -dist, -np.inf)
    if max_edge_km is not None:
        near = np.where(dist <= max_edge_km, near, -np.inf)
    return topk_mask(near, k_candidate)


def build_adjacency(
    lat: np.ndarray,
    lon: np.ndarray,
    train_series: np.ndarray | None,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build the final adjacency matrix together with its construction metadata.

    ``variant`` in the configuration selects the graph ablation variant:
    ``hybrid`` (main), ``geo`` (distance only) or ``pm`` (correlation only).
    The ``nograph`` and ``noedgebias`` variants are handled in the model.
    """
    g = cfg["graph"]
    variant = g.get("variant", "hybrid")
    max_edge_km = g.get("max_edge_km")

    dist = haversine_matrix(lat, lon)
    sigma_d = resolve_sigma_d(dist, g["sigma_d"])
    s_geo = rbf_kernel(dist, sigma_d)
    np.fill_diagonal(s_geo, 0.0)

    if variant == "geo":
        s_pm = np.zeros_like(s_geo)
        lam = 1.0
    else:
        if train_series is None:
            raise ValueError(f"Variant {variant!r} requires the train time series")
        s_pm = pearson_matrix(
            train_series,
            min_overlap_ratio=g["min_overlap_ratio"],
            clip_negative=g["clip_negative_corr"],
        )
        lam = 0.0 if variant == "pm" else float(g["lambda_geo"])

    w = symmetrize(combine(s_geo, s_pm, lam))

    # Candidates are restricted by geographic proximity first; the k-final
    # neighbours are then chosen by the combined score. Non-candidates get
    # minus infinity so they are never chosen; a node with fewer candidates
    # than k-final keeps all of its candidates.
    candidates = candidate_mask(dist, g["k_candidate"], max_edge_km)
    scored = np.where(candidates, w, -np.inf)
    final = topk_mask(scored, g["k_final"])

    # Undirected. A candidate with a zero score (e.g. a clipped correlation in
    # the pm variant) gets zero weight and is therefore not an edge.
    adj = np.where(final | final.T, w, 0.0)
    np.fill_diagonal(adj, 0.0)
    off_degree = (adj > 0).sum(axis=1)
    if g.get("add_self_loop", True):
        np.fill_diagonal(adj, 1.0)

    edge = adj > 0
    np.fill_diagonal(edge, False)
    meta = {
        "variant": variant,
        "lambda_geo": lam,
        "sigma_d_km": sigma_d,
        "max_edge_km": max_edge_km,
        "k_candidate": g["k_candidate"],
        "k_final": g["k_final"],
        "n_nodes": int(adj.shape[0]),
        "n_edges": int(edge.sum()),
        "mean_degree": float(off_degree.mean()),
        "max_edge_length_km": float(dist[edge].max()) if edge.any() else 0.0,
        # Nodes with fewer candidates than k-final, and nodes with no
        # neighbour at all (self loop only).
        "n_nodes_few_candidates": int((candidates.sum(axis=1) < g["k_final"]).sum()),
        "n_isolated_nodes": int((off_degree == 0).sum()),
    }
    return adj, meta

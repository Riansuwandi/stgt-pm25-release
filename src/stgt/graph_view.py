"""Inspection of a built graph.

This module only reads adjacency files stored in ``artifacts/graph/``; no
graph is rebuilt here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import project_root
from .graph import haversine_matrix

COUNTRY_COLORS = {
    "Japan": "#3b6ea5",
    "South Korea": "#c25a3a",
    "Thailand": "#4f9d69",
}
# Country names for Indonesian-language figures (lang="id").
COUNTRY_ID = {"Japan": "Jepang", "South Korea": "Korea Selatan", "Thailand": "Thailand"}


def graph_dir() -> Path:
    return project_root() / "artifacts" / "graph"


def save_adjacency(
    adj: np.ndarray, meta: dict[str, Any], tag: str, out: Path | None = None
) -> Path:
    """Save a compressed adjacency together with its metadata.

    A 1672 x 1672 adjacency is almost entirely zero, so a compressed ``.npz``
    is far smaller than a raw ``.npy``; this matters because the whole
    lambda x sigma_d grid has to be uploaded to Drive.
    """
    out = out or graph_dir()
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"adjacency_{tag}.npz"
    np.savez_compressed(path, adj=adj.astype(np.float32))
    (out / f"adjacency_{tag}.json").write_text(
        json.dumps({"tag": tag, **meta}, indent=2), encoding="utf-8"
    )
    return path


def load_adjacency(
    tag: str = "hybrid", root: Path | None = None
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load an adjacency together with its construction metadata.

    Accepts ``.npz`` (current format) and ``.npy`` (older format).
    """
    root = root or graph_dir()
    meta_path = root / f"adjacency_{tag}.json"
    npz, npy = root / f"adjacency_{tag}.npz", root / f"adjacency_{tag}.npy"
    if npz.exists():
        adj = np.load(npz)["adj"].astype(np.float64)
    elif npy.exists():
        adj = np.load(npy)
    else:
        raise FileNotFoundError(
            f"{npz} not found. Build it first with `stgt build-graph` "
            f"(tag {tag!r}), then upload artifacts/graph/ if training elsewhere."
        )
    return adj, json.loads(meta_path.read_text(encoding="utf-8"))


def summarize(
    adj: np.ndarray, meta: dict[str, Any], stations: pd.DataFrame
) -> str:
    """Text summary of the graph structure."""
    ids = meta["station_ids"]
    s = stations.set_index("location_id").loc[ids]
    dist = haversine_matrix(
        s["latitude"].to_numpy(float), s["longitude"].to_numpy(float)
    )

    off = ~np.eye(adj.shape[0], dtype=bool)
    edge = (adj > 0) & off
    degree = edge.sum(axis=1)
    edge_dist = dist[edge]
    edge_w = adj[edge]

    lines = ["Construction parameters"]
    for key in (
        "tag", "variant", "lambda_geo", "sigma_d_km", "max_edge_km",
        "k_candidate", "k_final", "n_nodes", "n_edges", "mean_degree",
        "max_edge_length_km", "n_nodes_few_candidates", "n_isolated_nodes",
    ):
        if key in meta:
            value = meta[key]
            value = f"{value:.4f}" if isinstance(value, float) else value
            lines.append(f"  {key:<14} {value}")

    lines += [
        "",
        "Node degree (without self loops)",
        f"  min {degree.min()} | median {np.median(degree):.0f} "
        f"| mean {degree.mean():.2f} | max {degree.max()}",
        "",
        "Distance between connected stations (km)",
    ]
    for q in (50, 90, 99, 100):
        lines.append(f"  p{q:<4} {np.percentile(edge_dist, q):9.1f}")

    lines += ["", "Edge weight"]
    for q in (0, 50, 100):
        lines.append(f"  p{q:<4} {np.percentile(edge_w, q):9.4f}")

    # How many edges cross a national border.
    country = s["country"].to_numpy()
    lintas = int((country[np.where(edge)[0]] != country[np.where(edge)[1]]).sum())
    lines += [
        "",
        f"Cross-border edges : {lintas} of {int(edge.sum())} directed "
        f"({lintas / edge.sum():.2%})",
    ]
    return "\n".join(lines)


def neighbours(
    adj: np.ndarray, meta: dict[str, Any], stations: pd.DataFrame, station_id: int
) -> pd.DataFrame:
    """Neighbours of one station with their distance and edge weight."""
    ids = meta["station_ids"]
    if station_id not in ids:
        raise KeyError(f"Station {station_id} is not in this graph.")
    i = ids.index(station_id)

    s = stations.set_index("location_id").loc[ids]
    dist = haversine_matrix(
        s["latitude"].to_numpy(float), s["longitude"].to_numpy(float)
    )

    j = np.where((adj[i] > 0) & (np.arange(len(ids)) != i))[0]
    order = j[np.argsort(-adj[i, j])]
    return pd.DataFrame(
        {
            "location_id": [ids[k] for k in order],
            "country": s["country"].to_numpy()[order],
            "distance_km": dist[i, order].round(2),
            "edge_weight": adj[i, order].round(4),
        }
    )


def plot(
    adj: np.ndarray,
    meta: dict[str, Any],
    stations: pd.DataFrame,
    out: Path | None = None,
    max_edges: int = 20000,
    lang: str = "en",
) -> Path:
    """Draw a map of the stations and graph edges and save it as PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    ids = meta["station_ids"]
    s = stations.set_index("location_id").loc[ids]
    lat = s["latitude"].to_numpy(float)
    lon = s["longitude"].to_numpy(float)

    # Each undirected edge is drawn once.
    upper = np.triu(adj > 0, k=1)
    i, j = np.where(upper)
    n_pairs = len(i)  # counted before subsampling so the title reports every edge
    if len(i) > max_edges:
        pick = np.random.default_rng(0).choice(len(i), max_edges, replace=False)
        i, j = i[pick], j[pick]

    segments = np.stack([np.c_[lon[i], lat[i]], np.c_[lon[j], lat[j]]], axis=1)

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.add_collection(
        LineCollection(segments, colors="#8a8a8a", linewidths=0.25, alpha=0.5, zorder=1)
    )
    en = lang == "en"
    for country, color in COUNTRY_COLORS.items():
        sel = s["country"].to_numpy() == country
        if sel.any():
            name = country if en else COUNTRY_ID.get(country, country)
            ax.scatter(
                lon[sel], lat[sel], s=4, c=color, label=f"{name} ({sel.sum()})",
                zorder=2, edgecolors="none",
            )

    def num(value: Any) -> str:
        # Indonesian figures use a decimal comma; English figures use a point.
        text = f"{float(value):g}"
        return text if en else text.replace(".", ",")

    sigma = meta.get("sigma_d_km")
    ax.set_xlabel("Longitude" if en else "Bujur")
    ax.set_ylabel("Latitude" if en else "Lintang")
    ax.set_title(
        f"Graph {meta.get('tag', meta['variant'])}: {meta['n_nodes']} "
        f"{'stations' if en else 'stasiun'}, "
        f"{n_pairs} {'undirected edges' if en else 'edge berpasangan'}, k-final {meta.get('k_final')}, "
        f"$\\lambda$ = {num(meta.get('lambda_geo'))}"
        + (f", $\\sigma_d$ = {num(sigma)} km" if sigma is not None else "")
    )
    ax.legend(loc="lower right", frameon=True, markerscale=3)
    ax.set_aspect(1.0 / np.cos(np.radians(np.mean(lat))))
    ax.grid(alpha=0.2, linewidth=0.5)
    fig.tight_layout()

    out = out or graph_dir() / f"graph_{meta.get('tag', meta['variant'])}.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out

import numpy as np

from stgt.graph import (
    build_adjacency,
    haversine_matrix,
    pearson_matrix,
    rbf_kernel,
    symmetrize,
)

CFG = {
    "graph": {
        "lambda_geo": 0.5,
        "sigma_d": "median",
        "k_candidate": 4,
        "k_final": 2,
        "min_overlap_ratio": 0.30,
        "clip_negative_corr": True,
        "add_self_loop": True,
        "variant": "hybrid",
    }
}

LAT = np.array([35.0, 35.1, 35.2, 36.0, 37.0, 38.0])
LON = np.array([139.0, 139.1, 139.2, 140.0, 141.0, 142.0])


def test_haversine_symmetric_zero_diagonal():
    d = haversine_matrix(LAT, LON)
    assert np.allclose(d, d.T)
    assert np.allclose(np.diag(d), 0.0)


def test_haversine_known_distance():
    # one degree of latitude is about 111 km
    d = haversine_matrix(np.array([0.0, 1.0]), np.array([0.0, 0.0]))
    assert 110.0 < d[0, 1] < 112.0


def test_rbf_decreases_with_distance():
    s = rbf_kernel(np.array([0.0, 10.0, 100.0]), sigma_d=50.0)
    assert s[0] == 1.0
    assert s[0] > s[1] > s[2]


def test_pearson_identical_series_is_one():
    rng = np.random.default_rng(0)
    base = rng.normal(size=500)
    series = np.stack([base, base, rng.normal(size=500)], axis=1)
    c = pearson_matrix(series)
    assert np.isclose(c[0, 1], 1.0)
    assert abs(c[0, 2]) < 0.2


def test_pearson_insufficient_overlap_is_zero():
    series = np.full((100, 2), np.nan)
    series[:10, 0] = np.arange(10)
    series[:10, 1] = np.arange(10)
    # only 10 percent overlap, below the 30 percent threshold
    assert pearson_matrix(series, min_overlap_ratio=0.30)[0, 1] == 0.0


def test_symmetrize():
    w = np.array([[0.0, 1.0], [0.0, 0.0]])
    assert np.allclose(symmetrize(w), [[0.0, 0.5], [0.5, 0.0]])


def test_adjacency_symmetric_with_bounded_degree():
    rng = np.random.default_rng(1)
    series = rng.normal(size=(500, len(LAT)))
    adj, meta = build_adjacency(LAT, LON, series, CFG)
    assert np.allclose(adj, adj.T), "the graph must be undirected"
    assert np.allclose(np.diag(adj), 1.0), "self loops must be present"
    off = adj - np.diag(np.diag(adj))
    # symmetrisation can raise the degree, but not without bound
    assert (off > 0).sum(axis=1).max() <= 2 * CFG["graph"]["k_final"]
    assert meta["n_nodes"] == len(LAT)


def test_geo_variant_needs_no_time_series():
    cfg = {"graph": {**CFG["graph"], "variant": "geo"}}
    adj, meta = build_adjacency(LAT, LON, None, cfg)
    assert meta["lambda_geo"] == 1.0
    assert np.allclose(adj, adj.T)


# --------------------------------------------------------------------------
# distance threshold and candidate set
# --------------------------------------------------------------------------

# Two clusters about 1000 km apart: there must be no edge between them.
LAT_JAUH = np.array([35.0, 35.05, 35.1, 35.15, 44.0, 44.05])
LON_JAUH = np.array([139.0, 139.05, 139.1, 139.15, 139.0, 139.05])


def _cfg_jauh(**over):
    return {"graph": {**CFG["graph"], "sigma_d": 100.0, "max_edge_km": 300.0,
                      "k_candidate": 4, "k_final": 3, **over}}


def test_candidates_within_distance_threshold():
    from stgt.graph import candidate_mask

    d = haversine_matrix(LAT_JAUH, LON_JAUH)
    cand = candidate_mask(d, k_candidate=4, max_edge_km=300.0)
    assert not (cand & (d > 300.0)).any()
    # The small cluster (2 nodes) has only 1 candidate; it is not padded from far away.
    assert cand[4].sum() == 1 and cand[5].sum() == 1


def test_no_edge_beyond_distance_threshold():
    rng = np.random.default_rng(2)
    series = rng.normal(size=(500, len(LAT_JAUH)))
    adj, meta = build_adjacency(LAT_JAUH, LON_JAUH, series, _cfg_jauh())
    d = haversine_matrix(LAT_JAUH, LON_JAUH)
    off = (adj > 0) & ~np.eye(len(adj), dtype=bool)
    assert not (off & (d > 300.0)).any()
    assert meta["max_edge_length_km"] <= 300.0
    assert meta["n_nodes_few_candidates"] == 2


def test_k_final_only_from_candidates_even_with_zero_scores():
    """The pm variant with zero correlation must not pull edges from outside the candidates."""
    series = np.full((500, len(LAT_JAUH)), np.nan)  # zero overlap -> correlation 0
    adj, meta = build_adjacency(LAT_JAUH, LON_JAUH, series, _cfg_jauh(variant="pm"))
    d = haversine_matrix(LAT_JAUH, LON_JAUH)
    off = (adj > 0) & ~np.eye(len(adj), dtype=bool)
    assert not (off & (d > 300.0)).any()
    # Every score is zero, so there are no edges; only self loops remain.
    assert meta["n_edges"] == 0 and meta["n_isolated_nodes"] == len(LAT_JAUH)
    assert np.allclose(np.diag(adj), 1.0)


def test_isolated_node_keeps_self_loop():
    lat = np.array([35.0, 35.05, 50.0])
    lon = np.array([139.0, 139.05, 100.0])
    cfg = _cfg_jauh(variant="geo", k_candidate=2, k_final=1)
    adj, meta = build_adjacency(lat, lon, None, cfg)
    assert meta["n_isolated_nodes"] == 1
    assert adj[2, 2] == 1.0 and adj[2, :2].sum() == 0.0

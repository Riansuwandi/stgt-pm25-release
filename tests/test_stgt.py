"""Tests for the STGT architecture.

These tests need torch; the whole module is skipped if torch cannot be loaded.
"""

import numpy as np
import pytest

try:
    import torch
except (ImportError, OSError) as exc:  # torch may fail to load on some systems
    pytest.skip(f"torch could not be loaded: {exc}", allow_module_level=True)

from stgt.models.stgt import (  # noqa: E402
    STGT,
    STGTConfig,
    SpatialGraphAttention,
    TemporalSelfAttention,
    edges_from_adjacency,
    masked_huber_loss,
)

N_STATION, N_FEATURE, N_HORIZON, T = 6, 24, 5, 8


def _adjacency(seed: int = 0) -> np.ndarray:
    """Small undirected graph with self loops, like the output of graph construction."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.2, 1.0, size=(N_STATION, N_STATION))
    w = (w + w.T) / 2.0
    keep = np.zeros((N_STATION, N_STATION), dtype=bool)
    for i in range(N_STATION):
        order = np.argsort(-w[i])
        keep[i, order[:2]] = True
    keep |= keep.T
    adj = np.where(keep, w, 0.0)
    np.fill_diagonal(adj, 1.0)
    return adj


def _cfg(**kw) -> STGTConfig:
    base = dict(
        n_features=N_FEATURE, n_horizons=N_HORIZON, d_model=32, n_heads=4,
        n_spatial_blocks=1, n_temporal_blocks=1, dropout=0.0,
    )
    base.update(kw)
    return STGTConfig(**base)


# --------------------------------------------------------------------------
# edge list
# --------------------------------------------------------------------------

def test_edge_list_recovers_adjacency():
    adj = _adjacency()
    edge_index, edge_weight = edges_from_adjacency(adj)
    src, dst = edge_index
    rebuilt = np.zeros_like(adj)
    rebuilt[dst.numpy(), src.numpy()] = edge_weight.numpy()
    np.testing.assert_allclose(rebuilt, adj, rtol=1e-6)


def test_edge_count_equals_nonzero_entries():
    adj = _adjacency()
    edge_index, _ = edges_from_adjacency(adj)
    assert edge_index.shape[1] == int((adj > 0).sum())


def test_empty_graph_rejected():
    with pytest.raises(ValueError, match="has no edges"):
        edges_from_adjacency(np.zeros((4, 4)))


# --------------------------------------------------------------------------
# spatial attention: equivalent to the dense formulation
# --------------------------------------------------------------------------

def _dense_reference(layer, x, adj, beta):
    """Masked, edge-biased attention computed on the full N x N matrix."""
    b, t, n, d = x.shape
    h, dh = layer.n_heads, layer.d_head
    flat = x.reshape(b * t, n, d)
    q, k, v = layer.qkv(flat).chunk(3, dim=-1)
    q = q.view(b * t, n, h, dh).permute(0, 2, 1, 3)      # (M, H, N, dh)
    k = k.view(b * t, n, h, dh).permute(0, 2, 1, 3)
    v = v.view(b * t, n, h, dh).permute(0, 2, 1, 3)

    score = q @ k.transpose(-1, -2) / np.sqrt(dh)
    a = torch.from_numpy(adj).float()
    score = score + beta * a                              # edge-weight bias
    score = score.masked_fill(a == 0, float("-inf"))      # adjacency mask
    out = torch.softmax(score, dim=-1) @ v
    out = out.permute(0, 2, 1, 3).reshape(b * t, n, d)
    return layer.proj(out).view(b, t, n, d)


def test_sparse_attention_matches_dense():
    torch.manual_seed(0)
    adj = _adjacency()
    beta = 0.7
    layer = SpatialGraphAttention(32, 4, edge_bias_beta=beta).eval()
    edge_index, edge_weight = edges_from_adjacency(adj)
    x = torch.randn(2, 3, N_STATION, 32)

    with torch.no_grad():
        jarang = layer(x, edge_index, edge_weight)
        dense = _dense_reference(layer, x, adj, beta)
    torch.testing.assert_close(jarang, dense, rtol=1e-5, atol=1e-5)


def test_attention_weights_sum_to_one_per_node():
    from stgt.models.stgt import _segment_softmax

    adj = _adjacency()
    edge_index, _ = edges_from_adjacency(adj)
    dst = edge_index[1]
    score = torch.randn(3, edge_index.shape[1], 4)
    alpha = _segment_softmax(score, dst, N_STATION)

    total = torch.zeros(3, N_STATION, 4)
    total.index_add_(1, dst, alpha)
    torch.testing.assert_close(total, torch.ones_like(total), rtol=1e-5, atol=1e-5)


def test_unconnected_nodes_exchange_no_information():
    """Changing one node's features may only affect its graph neighbours."""
    torch.manual_seed(1)
    adj = _adjacency()
    layer = SpatialGraphAttention(32, 4).eval()
    edge_index, edge_weight = edges_from_adjacency(adj)

    x = torch.randn(1, 1, N_STATION, 32)
    ubah = x.clone()
    ubah[0, 0, 0] += 10.0

    with torch.no_grad():
        beda = (layer(x, edge_index, edge_weight)
                - layer(ubah, edge_index, edge_weight)).abs().sum(-1)[0, 0]

    tetangga = adj[:, 0] > 0          # nodes that receive from node 0
    assert (beda[torch.from_numpy(tetangga)] > 1e-6).all()
    assert (beda[torch.from_numpy(~tetangga)] < 1e-6).all()


# --------------------------------------------------------------------------
# temporal attention
# --------------------------------------------------------------------------

def test_causal_mask_hides_future():
    torch.manual_seed(2)
    layer = TemporalSelfAttention(32, 4, dropout=0.0).eval()
    x = torch.randn(1, T, N_STATION, 32)
    ubah = x.clone()
    ubah[0, -1] += 5.0                # corrupt the last timestep

    with torch.no_grad():
        a, b = layer(x), layer(ubah)
    # Timesteps before the changed one must not change.
    torch.testing.assert_close(a[:, :-1], b[:, :-1], rtol=1e-5, atol=1e-5)
    assert (a[:, -1] - b[:, -1]).abs().max() > 1e-4


# --------------------------------------------------------------------------
# full model
# --------------------------------------------------------------------------

def test_output_shape():
    torch.manual_seed(3)
    adj = _adjacency()
    model = STGT(_cfg()).eval()
    edge_index, edge_weight = edges_from_adjacency(adj)
    x = torch.randn(2, T, N_STATION, N_FEATURE)
    with torch.no_grad():
        y = model(x, edge_index, edge_weight)
    assert y.shape == (2, N_STATION, N_HORIZON)
    assert torch.isfinite(y).all()


def test_nograph_variant_runs_without_edges():
    torch.manual_seed(4)
    model = STGT(_cfg(variant="nograph")).eval()
    assert all(b.spatial is None for b in model.blocks)
    x = torch.randn(1, T, N_STATION, N_FEATURE)
    with torch.no_grad():
        assert model(x).shape == (1, N_STATION, N_HORIZON)


def test_noedgebias_variant_ignores_edge_weights():
    """The adjacency is still a mask, but no longer a score bias."""
    torch.manual_seed(5)
    adj = _adjacency()
    model = STGT(_cfg(variant="noedgebias")).eval()
    edge_index, w = edges_from_adjacency(adj)
    x = torch.randn(1, T, N_STATION, N_FEATURE)
    with torch.no_grad():
        a = model(x, edge_index, w)
        b = model(x, edge_index, w * 3.0)     # weights changed, the result must be the same
    torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)


def test_edge_weights_matter_in_main_variant():
    torch.manual_seed(6)
    adj = _adjacency()
    model = STGT(_cfg(variant="hybrid")).eval()
    edge_index, w = edges_from_adjacency(adj)
    x = torch.randn(1, T, N_STATION, N_FEATURE)
    with torch.no_grad():
        a, b = model(x, edge_index, w), model(x, edge_index, w * 3.0)
    assert (a - b).abs().max() > 1e-5


def test_hybrid_variant_requires_edge_index():
    model = STGT(_cfg()).eval()
    with pytest.raises(ValueError, match="requires edge_index"):
        model(torch.randn(1, T, N_STATION, N_FEATURE))


def test_gradients_reach_every_parameter():
    torch.manual_seed(7)
    adj = _adjacency()
    model = STGT(_cfg())
    edge_index, w = edges_from_adjacency(adj)
    x = torch.randn(1, T, N_STATION, N_FEATURE)
    target = torch.randn(1, N_STATION, N_HORIZON)
    mask = torch.ones_like(target, dtype=torch.bool)

    masked_huber_loss(model(x, edge_index, w), target, mask).backward()
    tanpa_grad = [n for n, p in model.named_parameters()
                  if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
    assert not tanpa_grad, f"parameter tanpa gradien: {tanpa_grad}"


def test_block_count_follows_config():
    model = STGT(_cfg(n_spatial_blocks=1, n_temporal_blocks=2))
    assert len(model.blocks) == 2
    assert model.blocks[0].spatial is not None
    assert model.blocks[1].spatial is None      # the second block is temporal only
    assert all(b.temporal is not None for b in model.blocks)


# --------------------------------------------------------------------------
# loss
# --------------------------------------------------------------------------

def test_loss_ignores_masked_targets():
    pred = torch.zeros(2, 3, N_HORIZON)
    target = torch.zeros(2, 3, N_HORIZON)
    target[:, 0] = 1000.0
    mask = torch.ones_like(target, dtype=torch.bool)
    mask[:, 0] = False
    assert masked_huber_loss(pred, target, mask).item() == pytest.approx(0.0)


def test_loss_robust_to_nan_targets():
    pred = torch.zeros(1, 2, N_HORIZON, requires_grad=True)
    target = torch.full((1, 2, N_HORIZON), float("nan"))
    target[0, 0] = 2.0
    mask = torch.zeros_like(target, dtype=torch.bool)
    mask[0, 0] = True

    loss = masked_huber_loss(pred, target, mask, delta=1.0)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(pred.grad).all()
    # |2 - 0| > delta, so Huber is linear here: 1*2 - 0.5*1 = 1.5
    assert loss.item() == pytest.approx(1.5)


def test_loss_zero_when_all_targets_masked():
    pred = torch.randn(1, 3, N_HORIZON, requires_grad=True)
    target = torch.randn(1, 3, N_HORIZON)
    mask = torch.zeros_like(target, dtype=torch.bool)
    loss = masked_huber_loss(pred, target, mask)
    loss.backward()
    assert loss.item() == 0.0

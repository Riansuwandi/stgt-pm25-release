"""Baseline models.

Every trained baseline shares the STGT interface: input (B, T, N, F), output
(B, N, n_horizons), and ``edge_index`` and ``edge_weight`` arguments that
graph-free models ignore. The training loop, checkpoints and evaluation are
therefore shared without special cases, and the comparison is not affected by
procedural differences.

The graph-free Temporal Transformer is not defined here because it is
identical to the ``nograph`` STGT variant.

Graph convolution uses the symmetric normalisation D^-1/2 A D^-1/2 of an
adjacency that already contains self loops (the renormalisation trick of Kipf
and Welling), computed on the edge list so 1672 nodes do not need a dense
N x N matrix per sample.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .stgt import MultiHorizonHead, STGTConfig


def persistence(x_last: np.ndarray, n_horizons: int) -> np.ndarray:
    """Every horizon is set equal to the last observation.

    ``x_last`` has shape (n_samples, n_stations); the output adds a trailing
    horizon axis.
    """
    return np.repeat(x_last[..., None], n_horizons, axis=-1)


# --------------------------------------------------------------------------
# graph convolution on an edge list
# --------------------------------------------------------------------------

def gcn_norm(edge_index: torch.Tensor, edge_weight: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """Symmetrically normalised edge weights, D^-1/2 A D^-1/2."""
    src, dst = edge_index[0], edge_index[1]
    deg = edge_weight.new_zeros(n_nodes).index_add_(0, dst, edge_weight)
    inv = deg.clamp_min(1e-12).pow(-0.5)
    return edge_weight * inv[src] * inv[dst]


def propagate(x: torch.Tensor, edge_index: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
    """Neighbour aggregation: out[i] = sum_j norm_ij x[j]. ``x`` has shape (M, N, C).

    Computed in float32 for the same reason as the STGT spatial attention:
    atomic additions in bf16 lose precision.
    """
    src, dst = edge_index[0], edge_index[1]
    xf = x.float()
    out = xf.new_zeros(xf.shape)
    out.index_add_(1, dst, xf[:, src] * norm.view(1, -1, 1))
    return out.to(x.dtype)


class GraphConv(nn.Module):
    """One GCN layer: propagation followed by a linear transform.

    ``root`` adds a separate transform of the node's own features, so a
    station's value does not enter only through the average with its
    neighbours. The official STGCN code uses a similar connection
    (``x_gc + x_input``) that is not written in the paper's equations.
    """

    def __init__(self, c_in: int, c_out: int, root: bool = False):
        super().__init__()
        self.lin = nn.Linear(c_in, c_out)
        self.root = nn.Linear(c_in, c_out, bias=False) if root else None

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
        out = self.lin(propagate(x, edge_index, norm))
        return out if self.root is None else out + self.root(x)


class _Baseline(nn.Module):
    use_graph = False

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _norm(self, edge_index, edge_weight, n_nodes):
        if edge_index is None:
            raise ValueError(f"{type(self).__name__} requires edge_index and edge_weight")
        # The normalisation depends only on the static graph, so it is cached.
        key = (edge_index.data_ptr(), n_nodes, edge_index.device)
        if getattr(self, "_norm_key", None) != key:
            self._norm_cache = gcn_norm(edge_index, edge_weight.float(), n_nodes)
            self._norm_key = key
        return self._norm_cache


# --------------------------------------------------------------------------
# GRU: temporal only
# --------------------------------------------------------------------------

class GRUBaseline(_Baseline):
    """Temporal dependencies only, with no spatial structure.

    One GRU with shared weights runs on each station's series separately; the
    number of layers follows ``n_temporal_blocks``.
    """

    def __init__(self, cfg: STGTConfig):
        super().__init__()
        self.cfg = cfg
        layers = max(1, cfg.n_temporal_blocks)
        self.gru = nn.GRU(
            cfg.n_features, cfg.d_model, num_layers=layers, batch_first=True,
            dropout=cfg.dropout if layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = MultiHorizonHead(cfg.d_model, cfg.n_horizons)

    def forward(self, x, edge_index=None, edge_weight=None):
        b, t, n, f = x.shape
        seq = x.permute(0, 2, 1, 3).reshape(b * n, t, f)
        out, _ = self.gru(seq)
        return self.head(self.norm(out[:, -1].reshape(b, n, -1)))


# --------------------------------------------------------------------------
# STGCN (Yu et al., 2018), first-order graph convolution variant
# --------------------------------------------------------------------------

class TemporalGatedConv(nn.Module):
    """GLU-gated temporal convolution with a residual connection.

    Input and output have shape (B, C, N, T); the time length shrinks by
    ``kernel - 1``.
    """

    def __init__(self, c_in: int, c_out: int, kernel: int):
        super().__init__()
        self.kernel = kernel
        self.conv = nn.Conv2d(c_in, 2 * c_out, (1, kernel))
        self.align = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p, q = self.conv(x).chunk(2, dim=1)
        res = self.align(x)[..., self.kernel - 1:]
        return (p + res) * torch.sigmoid(q)


class STConvBlock(nn.Module):
    """Temporal - spatial - temporal sandwich (Yu et al., 2018)."""

    def __init__(self, c_in: int, c: int, kernel: int, dropout: float, root: bool = False):
        super().__init__()
        self.t1 = TemporalGatedConv(c_in, c, kernel)
        self.gc = GraphConv(c, c, root)
        self.t2 = TemporalGatedConv(c, c, kernel)
        # Per-node normalisation over channels; the original normalises [N, C]
        # jointly, which ties the model to a fixed number of nodes.
        self.norm = nn.LayerNorm(c)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, norm):
        h = self.t1(x)                                   # (B, C, N, T)
        b, c, n, t = h.shape
        g = h.permute(0, 3, 2, 1).reshape(b * t, n, c)
        g = torch.relu(self.gc(g, edge_index, norm))
        h = g.view(b, t, n, c).permute(0, 3, 2, 1)
        h = self.t2(h)
        h = self.norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.drop(h)


class STGCN(_Baseline):
    """Graph convolution with temporal convolution, without recurrence or attention."""

    use_graph = True

    def __init__(self, cfg: STGTConfig, kernel: int = 3, n_blocks: int = 2):
        super().__init__()
        self.cfg = cfg
        c = cfg.d_model
        remaining = cfg.input_hours - n_blocks * 2 * (kernel - 1)
        if remaining < 1:
            raise ValueError(f"input_hours {cfg.input_hours} is too short for STGCN")
        self.blocks = nn.ModuleList(
            STConvBlock(cfg.n_features if i == 0 else c, c, kernel, cfg.dropout, cfg.gcn_root)
            for i in range(n_blocks)
        )
        # Output layer: a temporal convolution that summarises the remaining window.
        self.out_conv = TemporalGatedConv(c, c, remaining)
        self.norm = nn.LayerNorm(c)
        self.head = MultiHorizonHead(c, cfg.n_horizons)

    def forward(self, x, edge_index=None, edge_weight=None):
        b, t, n, f = x.shape
        norm = self._norm(edge_index, edge_weight, n)
        h = x.permute(0, 3, 2, 1)                        # (B, F, N, T)
        for block in self.blocks:
            h = block(h, edge_index, norm)
        h = self.out_conv(h)[..., -1]                    # (B, C, N)
        return self.head(self.norm(h.permute(0, 2, 1)))


# --------------------------------------------------------------------------
# T-GCN (Zhao et al., 2019); named GCNGRU / "gcngru" in this code
# --------------------------------------------------------------------------

class TGCNCell(nn.Module):
    """GRU cell whose gates are computed with graph convolution."""

    def __init__(self, c_in: int, d: int, root: bool = False):
        super().__init__()
        self.gates = GraphConv(c_in + d, 2 * d, root)
        self.cand = GraphConv(c_in + d, d, root)

    def forward(self, x, h, edge_index, norm):
        r, u = torch.sigmoid(self.gates(torch.cat([x, h], -1), edge_index, norm)).chunk(2, -1)
        c = torch.tanh(self.cand(torch.cat([x, r * h], -1), edge_index, norm))
        return u * h + (1.0 - u) * c


class GCNGRU(_Baseline):
    """T-GCN: graph convolution followed by a gated recurrent unit."""

    use_graph = True

    def __init__(self, cfg: STGTConfig):
        super().__init__()
        self.cfg = cfg
        self.cell = TGCNCell(cfg.n_features, cfg.d_model, cfg.gcn_root)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = MultiHorizonHead(cfg.d_model, cfg.n_horizons)

    def forward(self, x, edge_index=None, edge_weight=None):
        b, t, n, f = x.shape
        norm = self._norm(edge_index, edge_weight, n)
        h = x.new_zeros(b, n, self.cfg.d_model)
        for step in range(t):
            h = self.cell(x[:, step], h, edge_index, norm)
        return self.head(self.norm(h))

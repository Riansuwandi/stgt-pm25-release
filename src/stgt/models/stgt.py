"""Spatio-Temporal Graph Transformer architecture.

Four components in sequence: input embedding, spatial graph transformer,
temporal transformer and a multi-horizon regression head.

Spatial attention is computed over an edge list, not a full N x N matrix.
With 1672 stations a full matrix has 2.8 million entries per head per
timestep, while the static graph has only about 14 thousand directed edges
(self loops included). Both give the same result, because pairs without an
edge receive a score of minus infinity and therefore a softmax weight of zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def edges_from_adjacency(adj: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert an adjacency matrix into an edge list with weights.

    Returns ``edge_index`` of shape (2, E) with rows ``src`` and ``dst``, and
    ``edge_weight`` of shape (E,). Edge (j -> i) exists when ``adj[i, j] > 0``,
    i.e. when node i may receive information from node j. Self loops are kept
    because they were added when the graph was built.
    """
    dst, src = np.nonzero(adj)
    if dst.size == 0:
        raise ValueError("The adjacency matrix has no edges at all.")
    weight = adj[dst, src]
    edge_index = torch.from_numpy(np.stack([src, dst])).long()
    return edge_index, torch.from_numpy(weight).float()


def _segment_softmax(
    score: torch.Tensor, dst: torch.Tensor, n_nodes: int
) -> torch.Tensor:
    """Softmax per destination node over all edges entering that node.

    ``score`` has shape (M, E, H). Normalisation runs over every j connected
    to i.
    """
    m, _, h = score.shape
    index = dst.view(1, -1, 1).expand_as(score)

    # Subtract the per-node maximum for numerical stability.
    amax = score.new_full((m, n_nodes, h), float("-inf"))
    amax.scatter_reduce_(1, index, score, reduce="amax", include_self=True)
    exp = torch.exp(score - amax.gather(1, index))

    denom = score.new_zeros((m, n_nodes, h))
    denom.scatter_add_(1, index, exp)
    return exp / denom.gather(1, index).clamp_min(1e-12)


class SpatialGraphAttention(nn.Module):
    """Self-attention between stations.

    The adjacency is used twice: as a mask that limits which nodes may
    exchange information, and as an additive bias on the attention score with
    scale beta. The graph topology is frozen, while the attention weights
    change with the input of each sample.
    """

    def __init__(self, d_model: int, n_heads: int, edge_bias_beta: float = 1.0):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} must be divisible by n_heads {n_heads}")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.beta = edge_bias_beta
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor
    ) -> torch.Tensor:
        """``x`` has shape (B, T, N, d); the output has the same shape."""
        b, t, n, d = x.shape
        src, dst = edge_index[0], edge_index[1]

        flat = x.reshape(b * t, n, d)
        q, k, v = self.qkv(flat).chunk(3, dim=-1)
        shape = (b * t, n, self.n_heads, self.d_head)
        # Gather, segment softmax and scatter run in float32 even when training
        # uses bf16 autocast: atomic additions in bf16 lose precision, and bf16
        # support for scatter_reduce varies across PyTorch versions. The linear
        # projections still run in bf16.
        q, k, v = (z.float().reshape(shape) for z in (q, k, v))

        # Scores are computed only for pairs connected by an edge.
        score = (q[:, dst] * k[:, src]).sum(-1) * self.scale
        score = score + self.beta * edge_weight.view(1, -1, 1)

        alpha = _segment_softmax(score, dst, n)

        messages = alpha.unsqueeze(-1) * v[:, src]           # (M, E, H, dh)
        out = messages.new_zeros((b * t, n, self.n_heads, self.d_head))
        out.index_add_(1, dst, messages)

        out = out.reshape(b * t, n, d).to(x.dtype)
        return self.proj(out).view(b, t, n, d)


class TemporalSelfAttention(nn.Module):
    """Scaled dot-product self-attention across hours for each station.

    A causal mask lets every timestep attend only to earlier times, as in a
    forecasting setting.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, n, d = x.shape
        # Each station is treated as a separate time series.
        seq = x.permute(0, 2, 1, 3).reshape(b * n, t, d)
        causal = torch.triu(
            torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1
        )
        out, _ = self.attn(seq, seq, seq, attn_mask=causal, need_weights=False)
        return out.view(b, n, t, d).permute(0, 2, 1, 3)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, expansion: int = 4, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, expansion * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expansion * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class STGTBlock(nn.Module):
    """One block: spatial graph attention, temporal attention, then an FFN.

    Normalisation is placed before each sublayer (pre-norm), and one final
    layer normalisation follows the last block.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        edge_bias_beta: float,
        use_spatial: bool,
        use_temporal: bool,
    ):
        super().__init__()
        self.spatial = (
            SpatialGraphAttention(d_model, n_heads, edge_bias_beta)
            if use_spatial
            else None
        )
        self.temporal = (
            TemporalSelfAttention(d_model, n_heads, dropout) if use_temporal else None
        )
        self.norm_spatial = nn.LayerNorm(d_model) if use_spatial else None
        self.norm_temporal = nn.LayerNorm(d_model) if use_temporal else None
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None,
        edge_weight: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.spatial is not None:
            x = x + self.drop(
                self.spatial(self.norm_spatial(x), edge_index, edge_weight)
            )
        if self.temporal is not None:
            x = x + self.drop(self.temporal(self.norm_temporal(x)))
        return x + self.drop(self.ffn(self.norm_ffn(x)))


class InputEmbedding(nn.Module):
    """Project PM2.5, meteorology, time features and masks to the latent size.

    A sinusoidal positional encoding is added to represent time order.
    """

    def __init__(self, n_features: int, d_model: int, max_len: int = 512):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.register_buffer("pos", self._sinusoidal(max_len, d_model), persistent=False)

    @staticmethod
    def _sinusoidal(max_len: int, d_model: int) -> torch.Tensor:
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` has shape (B, T, N, F); output (B, T, N, d)."""
        h = self.proj(x)
        return h + self.pos[: x.shape[1]].view(1, -1, 1, h.shape[-1])


class MultiHorizonHead(nn.Module):
    """Two-layer MLP with GELU activation."""

    def __init__(self, d_model: int, n_horizons: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden or 2 * d_model
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, n_horizons)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


@dataclass
class STGTConfig:
    n_features: int
    n_horizons: int
    d_model: int = 64
    n_heads: int = 4
    n_spatial_blocks: int = 2
    n_temporal_blocks: int = 2
    dropout: float = 0.1
    edge_bias_beta: float = 1.0
    variant: str = "hybrid"
    # Input window length; used by the notemporal variant and the STGCN baseline.
    input_hours: int = 24
    # Architecture: stgt, gru, stgcn or gcngru (gcngru = T-GCN in the paper).
    arch: str = "stgt"
    # STGCN and T-GCN baselines: add a separate weight for the node itself in
    # the graph convolution (the "-root" baselines). False gives the
    # formulation of the original papers.
    gcn_root: bool = False

    @classmethod
    def from_dict(
        cls, cfg: dict[str, Any], n_features: int, n_horizons: int
    ) -> "STGTConfig":
        m = cfg["model"]
        return cls(
            input_hours=cfg["window"]["input_hours"],
            arch=m.get("arch", "stgt"),
            gcn_root=m.get("gcn_root", False),
            n_features=n_features,
            n_horizons=n_horizons,
            d_model=m["d_model"],
            n_heads=m["n_heads"],
            n_spatial_blocks=m["n_spatial_blocks"],
            n_temporal_blocks=m["n_temporal_blocks"],
            dropout=m["dropout"],
            edge_bias_beta=m["edge_bias_beta"],
            variant=cfg["graph"].get("variant", "hybrid"),
        )


class STGT(nn.Module):
    """Full model.

    Graph ablation variants handled here: ``nograph`` removes every spatial
    module, ``noedgebias`` uses the adjacency only as a mask by setting beta to
    zero, and ``notemporal`` removes every temporal module. The ``geo``, ``pm``
    and ``hybrid`` variants differ in how the graph is built, not here.

    In ``notemporal`` the 24-hour history is not discarded: all hours are
    flattened into the feature axis before the embedding, so the model sees the
    same history but without attention across hours. Without this flattening
    the prediction would depend on the last hour only, which would test "no
    history" instead of "no temporal module".
    """

    def __init__(self, cfg: STGTConfig):
        super().__init__()
        self.cfg = cfg
        self.use_graph = cfg.variant != "nograph"
        self.flatten_time = cfg.variant == "notemporal"
        beta = 0.0 if cfg.variant == "noedgebias" else cfg.edge_bias_beta
        n_temporal = 0 if self.flatten_time else cfg.n_temporal_blocks

        n_blocks = max(cfg.n_spatial_blocks if self.use_graph else 0, n_temporal)
        if n_blocks < 1:
            raise ValueError("At least one spatial or temporal block is required")

        n_in = cfg.n_features * (cfg.input_hours if self.flatten_time else 1)
        self.embedding = InputEmbedding(n_in, cfg.d_model)
        self.blocks = nn.ModuleList(
            STGTBlock(
                cfg.d_model,
                cfg.n_heads,
                cfg.dropout,
                beta,
                use_spatial=self.use_graph and i < cfg.n_spatial_blocks,
                use_temporal=i < n_temporal,
            )
            for i in range(n_blocks)
        )
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = MultiHorizonHead(cfg.d_model, cfg.n_horizons)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``x`` has shape (B, T, N, F); output (B, N, n_horizons)."""
        if self.use_graph and edge_index is None:
            raise ValueError("This variant requires edge_index and edge_weight")

        if self.flatten_time:
            b, t, n, f = x.shape
            if t != self.cfg.input_hours:
                raise ValueError(f"notemporal needs {self.cfg.input_hours} hours, got {t}")
            x = x.permute(0, 2, 1, 3).reshape(b, 1, n, t * f)
        h = self.embedding(x)
        for block in self.blocks:
            h = block(h, edge_index, edge_weight)
        # Predictions come from the representation of the last input hour.
        return self.head(self.norm(h[:, -1]))

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def masked_huber_sum(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    delta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum of the Huber loss and the number of valid targets, not yet averaged.

    Kept separate from ``masked_huber_loss`` so gradient accumulation can sum
    numerators and denominators across micro-batches and divide once at the
    end. Dividing each micro-batch by its own count would over-weight
    micro-batches with few valid targets.
    """
    mask = mask.to(pred.dtype)
    # Masked targets may contain NaN; zero them first so NaN does not leak into
    # the gradient even though their contribution is multiplied by zero.
    safe = torch.nan_to_num(target, nan=0.0)
    per_element = F.huber_loss(pred, safe, reduction="none", delta=delta)
    return (per_element * mask).sum(), mask.sum()


def masked_huber_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    delta: float = 1.0,
) -> torch.Tensor:
    """Huber loss over targets that come from original observations only.

    Targets without a valid observation are excluded from the loss entirely.
    """
    total_loss, total_mask = masked_huber_sum(pred, target, mask, delta)
    if total_mask == 0:
        return pred.sum() * 0.0
    return total_loss / total_mask

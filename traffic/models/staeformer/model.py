"""STAEformer with separate attention over historical times and sensors."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from traffic.data.bundle import HISTORY, HORIZON

SOURCE = {
    "paper": "https://arxiv.org/abs/2308.10425",
    "repository": "https://github.com/XDZhelheim/STAEformer",
    "revision": "fc49d39b2f1a8e3cf37b6289d7240680e1690f3f",
    "reference_files": ["model/STAEformer.py", "model/STAEformer.yaml"],
}

SLOTS_PER_DAY = 288


class AttentionBlock(nn.Module):
    def __init__(self, width: int, heads: int, feed_forward_dim: int, dropout: float):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.attention_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, feed_forward_dim), nn.ReLU(), nn.Linear(feed_forward_dim, width)
        )
        self.feed_forward_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def _attend(self, sequence: torch.Tensor) -> torch.Tensor:
        head_width = self.attention.head_dim
        padding = (-head_width) % 8
        if not sequence.is_cuda or not padding:
            return self.attention(sequence, sequence, sequence, need_weights=False)[0]

        # Align CUDA attention heads for the memory-efficient kernel. Keep the original softmax scale.
        batch_size, length, width = sequence.shape
        heads = self.attention.num_heads
        qkv = F.linear(sequence, self.attention.in_proj_weight, self.attention.in_proj_bias)
        qkv = qkv.reshape(batch_size, length, 3, heads, head_width).permute(2, 0, 3, 1, 4)
        query, key, value = F.pad(qkv, (0, padding)).unbind()
        attended = F.scaled_dot_product_attention(query, key, value, scale=head_width ** -0.5)
        attended = attended[..., :head_width].transpose(1, 2).reshape(batch_size, length, width)
        return self.attention.out_proj(attended)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        attended = self._attend(sequence)
        state = self.attention_norm(sequence + self.dropout(attended))
        return self.feed_forward_norm(state + self.dropout(self.feed_forward(state)))


class STAEformer(nn.Module):
    """Map [B,12,N,3] histories to [B,12,N] standardized future speeds."""

    def __init__(self, num_nodes: int, config: Mapping):
        super().__init__()
        self.num_nodes = num_nodes
        speed_dim = config["speed_embedding_dim"]
        tod_dim = config["tod_embedding_dim"]
        dow_dim = config["dow_embedding_dim"]
        adaptive_dim = config["adaptive_embedding_dim"]
        self.width = speed_dim + tod_dim + dow_dim + adaptive_dim

        self.speed_embedding = nn.Linear(1, speed_dim)
        self.tod_embedding = nn.Embedding(SLOTS_PER_DAY, tod_dim)
        self.dow_embedding = nn.Embedding(7, dow_dim)
        self.adaptive_embedding = nn.Parameter(torch.empty(HISTORY, num_nodes, adaptive_dim))
        nn.init.xavier_uniform_(self.adaptive_embedding)

        block_args = (self.width, config["num_heads"], config["feed_forward_dim"], config["dropout"])
        self.temporal = nn.Sequential(*(AttentionBlock(*block_args) for _ in range(config["num_layers"])))
        self.spatial = nn.Sequential(*(AttentionBlock(*block_args) for _ in range(config["num_layers"])))
        self.forecast = nn.Linear(HISTORY * self.width, HORIZON)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expected = (HISTORY, self.num_nodes, 3)
        if x.ndim != 4 or x.shape[1:] != expected:
            raise ValueError(f"Expected input [B,{HISTORY},{self.num_nodes},3], got {tuple(x.shape)}")
        batch_size = x.shape[0]
        tod = (x[..., 1] * SLOTS_PER_DAY).round().long()
        dow = x[..., 2].long()
        invalid = (tod < 0) | (tod >= SLOTS_PER_DAY) | (dow < 0) | (dow >= 7) | (dow != x[..., 2])
        if invalid.any():
            raise ValueError("Calendar channels must encode slots 0–287 and integer weekdays 0–6")
        embedded = torch.cat(
            (
                self.speed_embedding(x[..., :1]),
                self.tod_embedding(tod),
                self.dow_embedding(dow),
                self.adaptive_embedding.expand(batch_size, -1, -1, -1),
            ),
            dim=-1,
        )

        # Each sensor is an independent sequence of HISTORY time tokens.
        time_sequences = embedded.transpose(1, 2).reshape(batch_size * self.num_nodes, HISTORY, self.width)
        time_features = self.temporal(time_sequences).reshape(batch_size, self.num_nodes, HISTORY, self.width)

        # Each historical instant is an independent sequence of N sensor tokens.
        sensor_sequences = time_features.transpose(1, 2).reshape(batch_size * HISTORY, self.num_nodes, self.width)
        features = self.spatial(sensor_sequences).reshape(batch_size, HISTORY, self.num_nodes, self.width)
        return self.forecast(features.transpose(1, 2).flatten(start_dim=2)).transpose(1, 2)

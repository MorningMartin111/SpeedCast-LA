"""PyTorch DCRNN encoder and decoder based on Li et al. (ICLR 2018).

Reference: https://arxiv.org/abs/1707.01926
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from traffic.data.bundle import HISTORY, HORIZON


def diffusion_supports(adj_dir: np.ndarray | Tensor, steps: int) -> Tensor:
    """Return identity and powers 1 through steps of each directed random walk."""
    if type(steps) is not int or steps < 1:
        raise ValueError("diffusion_steps must be a positive integer")
    adjacency = torch.as_tensor(adj_dir, dtype=torch.float64, device="cpu").detach()
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1] or not len(adjacency):
        raise ValueError("adj_dir must be a nonempty square matrix")
    if not torch.isfinite(adjacency).all() or (adjacency < 0).any():
        raise ValueError("adj_dir must have finite nonnegative weights")

    identity = torch.eye(len(adjacency), dtype=adjacency.dtype, device=adjacency.device)
    supports = [identity]
    for graph in (adjacency, adjacency.T):
        degree = graph.sum(dim=1, keepdim=True)
        # A node with no neighbors in this direction contributes a zero row.
        walk = graph / degree.masked_fill(degree == 0, 1)
        power = walk
        supports.append(power)
        for _ in range(1, steps):
            power = power @ walk
            supports.append(power)
    return torch.stack(supports).to(dtype=torch.float32)


class DiffusionConvolution(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, support_count: int):
        super().__init__()
        self.projection = nn.Linear(in_channels * support_count, out_channels)

    def forward(self, features: Tensor, supports: Tensor) -> Tensor:
        # Each support row gathers source features into the corresponding output node.
        propagated = torch.einsum("knm,bmc->bnkc", supports, features)
        return self.projection(propagated.flatten(start_dim=2))


class DCGRUCell(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int, support_count: int):
        super().__init__()
        combined_channels = input_channels + hidden_channels
        self.gates = DiffusionConvolution(combined_channels, 2 * hidden_channels, support_count)
        self.candidate = DiffusionConvolution(combined_channels, hidden_channels, support_count)

    def forward(self, features: Tensor, state: Tensor, supports: Tensor) -> Tensor:
        combined = torch.cat((features, state), dim=-1)
        reset, update = self.gates(combined, supports).sigmoid().chunk(2, dim=-1)
        candidate_input = torch.cat((features, reset * state), dim=-1)
        candidate = self.candidate(candidate_input, supports).tanh()
        return update * state + (1 - update) * candidate


class DCRNN(nn.Module):
    """Map [batch, 12, nodes, 3] to standardized speed [batch, 12, nodes].

    The decoder starts with a zero input and feeds each predicted speed into
    the next step. It only uses the historical features and the directed graph.
    """

    def __init__(self, adj_dir: np.ndarray | Tensor, *, hidden_channels: int = 32,
                 num_layers: int = 2, diffusion_steps: int = 2):
        super().__init__()
        if any(type(value) is not int or value < 1 for value in (hidden_channels, num_layers)):
            raise ValueError("hidden_channels and num_layers must be positive integers")
        supports = diffusion_supports(adj_dir, diffusion_steps)
        self.register_buffer("supports", supports)
        self.node_count = supports.shape[-1]
        self.hidden_channels = hidden_channels
        self.encoder = nn.ModuleList([
            DCGRUCell(3 if layer == 0 else hidden_channels, hidden_channels, len(supports))
            for layer in range(num_layers)
        ])
        self.decoder = nn.ModuleList([
            DCGRUCell(1 if layer == 0 else hidden_channels, hidden_channels, len(supports))
            for layer in range(num_layers)
        ])
        self.output = nn.Linear(hidden_channels, 1)

    def _step(self, cells: nn.ModuleList, features: Tensor, states: list[Tensor]) -> list[Tensor]:
        next_states = []
        for cell, state in zip(cells, states, strict=True):
            features = cell(features, state, self.supports)
            next_states.append(features)
        return next_states

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or tuple(x.shape[1:]) != (HISTORY, self.node_count, 3):
            raise ValueError(f"Expected x[B,{HISTORY},{self.node_count},3], got {tuple(x.shape)}")

        initial_state = x.new_zeros(x.shape[0], self.node_count, self.hidden_channels)
        states = [initial_state] * len(self.encoder)
        for features in x.unbind(dim=1):
            states = self._step(self.encoder, features, states)

        decoder_input = x.new_zeros(x.shape[0], self.node_count, 1)
        predictions = []
        for _ in range(HORIZON):
            states = self._step(self.decoder, decoder_input, states)
            decoder_input = self.output(states[-1])
            predictions.append(decoder_input.squeeze(-1))
        return torch.stack(predictions, dim=1)

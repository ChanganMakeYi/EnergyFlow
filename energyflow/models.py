from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 256, depth: int = 3):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(depth - 1):
            layers += [nn.Linear(d, hidden_dim), nn.SiLU()]
            d = hidden_dim
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FlowFieldNet(nn.Module):
    """Conditional velocity field v_theta(x_t, t, c)."""

    def __init__(self, state_dim: int, context_dim: int, hidden_dim: int = 256):
        super().__init__()
        in_dim = state_dim + 1 + context_dim
        self.model = MLP(in_dim, state_dim, hidden_dim=hidden_dim)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.model(torch.cat([x_t, t, context], dim=-1))


class EnergyResidualNet(nn.Module):
    """Learned residual scalar energy E_learned(x, c)."""

    def __init__(self, state_dim: int, context_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.model = MLP(state_dim + context_dim, 1, hidden_dim=hidden_dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.model(torch.cat([x, context], dim=-1)).squeeze(-1)

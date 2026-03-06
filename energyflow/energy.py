from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .models import EnergyResidualNet
from .state import StateLayout, split_state


@dataclass
class EnergyWeights:
    clash: float = 1.0
    pocket_pull: float = 0.25
    torsion_prior: float = 0.1
    learned_scale: float = 0.5


class HybridEnergy(nn.Module):
    """Hybrid differentiable energy: E_phys + alpha * E_learned.

    The physical terms below are intentionally simple and smooth for stable gradients:
      - clash: penalize large translation norms as rough pocket-boundary proxy
      - pocket_pull: soft attraction towards pocket center provided in context[:, :3]
      - torsion_prior: periodic torsion regularization
    """

    def __init__(
        self,
        layout: StateLayout,
        context_dim: int,
        residual_net: EnergyResidualNet | None = None,
        weights: EnergyWeights | None = None,
    ):
        super().__init__()
        self.layout = layout
        self.weights = weights or EnergyWeights()
        self.residual = residual_net or EnergyResidualNet(layout.dim, context_dim)

    def physical_energy(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        t, _r, torsion = split_state(x, self.layout)
        pocket_center = context[:, :3]

        clash = torch.nn.functional.softplus(torch.linalg.norm(t, dim=-1) - 4.0)
        pocket_pull = torch.linalg.norm(t - pocket_center, dim=-1)
        torsion_prior = 1.0 - torch.cos(torsion)
        torsion_prior = torsion_prior.mean(dim=-1)

        return (
            self.weights.clash * clash
            + self.weights.pocket_pull * pocket_pull
            + self.weights.torsion_prior * torsion_prior
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        e_phys = self.physical_energy(x, context)
        e_res = self.residual(x, context)
        return e_phys + self.weights.learned_scale * e_res

    def gradient(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x_req = x.detach().clone().requires_grad_(True)
        e = self.forward(x_req, context)
        grad = torch.autograd.grad(e.sum(), x_req, create_graph=False)[0]
        return grad

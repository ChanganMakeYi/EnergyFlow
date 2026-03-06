from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LossWeights:
    fm: float = 1.0
    rank: float = 0.25
    consistency: float = 0.2
    grad_reg: float = 0.01


def flow_matching_loss(v_pred: torch.Tensor, u_target: torch.Tensor) -> torch.Tensor:
    return torch.mean((v_pred - u_target) ** 2)


def margin_ranking_energy_loss(
    e_pos: torch.Tensor,
    e_neg: torch.Tensor,
    margin: float = 1.0,
) -> torch.Tensor:
    return torch.relu(margin + e_pos - e_neg).mean()


def energy_consistency_loss(v: torch.Tensor, v_guided: torch.Tensor) -> torch.Tensor:
    return torch.mean((v - v_guided) ** 2)


def grad_norm_regularization(grad_e: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.sum(grad_e**2, dim=-1))

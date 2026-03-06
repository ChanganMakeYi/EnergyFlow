from __future__ import annotations

from dataclasses import dataclass

import torch

from .bridges import sample_bridge_batch
from .energy import HybridEnergy
from .losses import (
    LossWeights,
    energy_consistency_loss,
    flow_matching_loss,
    grad_norm_regularization,
    margin_ranking_energy_loss,
)


@dataclass
class TrainConfig:
    guidance_strength: float = 0.5
    rank_margin: float = 1.0
    lr: float = 1e-3


def training_step(
    flow_model,
    energy_model: HybridEnergy,
    optimizer: torch.optim.Optimizer,
    x0: torch.Tensor,
    x1: torch.Tensor,
    context: torch.Tensor,
    weights: LossWeights | None = None,
    cfg: TrainConfig | None = None,
) -> dict[str, float]:
    weights = weights or LossWeights()
    cfg = cfg or TrainConfig()

    t, x_t, u_t = sample_bridge_batch(x0, x1)
    v = flow_model(x_t, t, context)

    fm = flow_matching_loss(v, u_t)

    e_pos = energy_model(x1, context)
    e_neg = energy_model(x0, context)
    rank = margin_ranking_energy_loss(e_pos, e_neg, margin=cfg.rank_margin)

    grad_e = energy_model.gradient(x_t, context)
    v_guided = v - cfg.guidance_strength * grad_e
    cons = energy_consistency_loss(v, v_guided)

    reg = grad_norm_regularization(grad_e)

    loss = weights.fm * fm + weights.rank * rank + weights.consistency * cons + weights.grad_reg * reg

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    return {
        "loss": float(loss.item()),
        "fm": float(fm.item()),
        "rank": float(rank.item()),
        "cons": float(cons.item()),
        "reg": float(reg.item()),
    }

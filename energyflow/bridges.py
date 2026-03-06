from __future__ import annotations

import torch


def linear_bridge(x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Linear interpolation bridge for conditional flow matching.

    t shape: [B, 1] or broadcastable to x.
    """

    return (1.0 - t) * x0 + t * x1


def linear_bridge_velocity(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Constant target velocity for linear bridge."""

    return x1 - x0


def sample_bridge_batch(x0: torch.Tensor, x1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample t, bridge state x_t and target velocity u_t."""

    b = x0.shape[0]
    t = torch.rand(b, 1, device=x0.device, dtype=x0.dtype)
    x_t = linear_bridge(x0, x1, t)
    u_t = linear_bridge_velocity(x0, x1)
    return t, x_t, u_t

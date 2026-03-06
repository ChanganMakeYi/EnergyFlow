from __future__ import annotations

import torch


class EnergyGuidedFlowSampler:
    """Euler ODE sampler for dx/dt = v_theta - gamma(t) * M^{-1} grad E.

    Uses diagonal scaling vector inv_mass to normalize state subspaces.
    """

    def __init__(self, n_steps: int = 50):
        self.n_steps = n_steps

    @staticmethod
    def default_gamma(t_scalar: float) -> float:
        # stronger guidance near terminal time
        return 0.2 + 0.8 * t_scalar

    def sample(
        self,
        x0: torch.Tensor,
        context: torch.Tensor,
        flow_model,
        energy_model,
        inv_mass: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x0.clone()
        dt = 1.0 / self.n_steps
        inv_mass = inv_mass if inv_mass is not None else torch.ones_like(x)

        for k in range(self.n_steps):
            t_scalar = k / max(1, self.n_steps - 1)
            t = torch.full((x.shape[0], 1), t_scalar, device=x.device, dtype=x.dtype)
            v = flow_model(x, t, context)
            g = energy_model.gradient(x, context)
            gamma = self.default_gamma(t_scalar)
            x = x + dt * (v - gamma * inv_mass * g)
        return x

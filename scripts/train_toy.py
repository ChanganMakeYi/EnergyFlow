from __future__ import annotations

import torch

from energyflow.energy import HybridEnergy
from energyflow.losses import LossWeights
from energyflow.models import FlowFieldNet
from energyflow.sampler import EnergyGuidedFlowSampler
from energyflow.state import StateLayout
from energyflow.train import training_step


def make_synthetic_batch(batch_size: int, state_dim: int, context_dim: int):
    x0 = torch.randn(batch_size, state_dim)
    # synthetic target near context-dependent translation center
    context = torch.randn(batch_size, context_dim)
    x1 = 0.25 * torch.randn(batch_size, state_dim)
    x1[:, :3] = context[:, :3] + 0.1 * torch.randn(batch_size, 3)
    return x0, x1, context


def main() -> None:
    torch.manual_seed(7)

    layout = StateLayout(n_torsion=8)
    state_dim = layout.dim
    context_dim = 32

    flow = FlowFieldNet(state_dim=state_dim, context_dim=context_dim)
    energy = HybridEnergy(layout=layout, context_dim=context_dim)

    optimizer = torch.optim.Adam(list(flow.parameters()) + list(energy.parameters()), lr=1e-3)

    for step in range(50):
        x0, x1, c = make_synthetic_batch(batch_size=64, state_dim=state_dim, context_dim=context_dim)
        stats = training_step(flow, energy, optimizer, x0, x1, c, weights=LossWeights())
        if step % 10 == 0:
            print(f"step={step:03d} loss={stats['loss']:.4f} fm={stats['fm']:.4f} rank={stats['rank']:.4f}")

    sampler = EnergyGuidedFlowSampler(n_steps=30)
    x0, _x1, c = make_synthetic_batch(batch_size=16, state_dim=state_dim, context_dim=context_dim)
    x_hat = sampler.sample(x0=x0, context=c, flow_model=flow, energy_model=energy)
    print("sampled batch shape:", tuple(x_hat.shape))


if __name__ == "__main__":
    main()

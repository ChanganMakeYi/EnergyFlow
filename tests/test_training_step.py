import torch

from energyflow.energy import HybridEnergy
from energyflow.models import FlowFieldNet
from energyflow.state import StateLayout
from energyflow.train import training_step


def test_training_step_runs():
    torch.manual_seed(0)
    layout = StateLayout(n_torsion=4)
    state_dim = layout.dim
    context_dim = 12

    flow = FlowFieldNet(state_dim=state_dim, context_dim=context_dim, hidden_dim=64)
    energy = HybridEnergy(layout=layout, context_dim=context_dim)
    optim = torch.optim.Adam(list(flow.parameters()) + list(energy.parameters()), lr=1e-3)

    x0 = torch.randn(8, state_dim)
    x1 = torch.randn(8, state_dim)
    c = torch.randn(8, context_dim)

    stats = training_step(flow, energy, optim, x0, x1, c)
    assert "loss" in stats and stats["loss"] >= 0

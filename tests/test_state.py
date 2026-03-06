import torch

from energyflow.state import DockingState, StateLayout


def test_flatten_roundtrip():
    layout = StateLayout(n_torsion=5)
    x = torch.randn(4, layout.dim)
    state = DockingState.from_flat(x, layout)
    out = state.flatten()
    assert out.shape == x.shape
    assert torch.allclose(out, x)

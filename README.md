# EnergyFlow Dock (research scaffold)

This repository provides a minimal, extensible implementation scaffold for:

- conditional Flow Matching on docking state space `(translation, rotation, torsion)`
- differentiable energy model with physics-inspired + learned residual terms
- energy-guided ODE sampling
- joint training loss with flow matching, ranking, and energy consistency

> This is not yet a full production docking pipeline; it is a clean baseline skeleton to accelerate research implementation.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
pytest
python scripts/train_toy.py
```

## Core design

- `energyflow/state.py`: docking state representation and flatten/unflatten operations.
- `energyflow/models.py`: conditional flow network and energy residual network.
- `energyflow/energy.py`: differentiable hybrid energy function.
- `energyflow/bridges.py`: flow-matching bridge and target velocity.
- `energyflow/losses.py`: `L_fm + L_rank + L_consistency + L_reg`.
- `energyflow/sampler.py`: energy-guided Euler ODE sampler.
- `energyflow/train.py`: single-step training utility and synthetic mini pipeline.

## Next steps

1. Replace synthetic context with real protein pocket + ligand graph encoders.
2. Swap toy physics terms with richer potentials / force-field approximations.
3. Add SE(3)-equivariant architecture and torsion-aware internal coordinates.
4. Integrate PDBBind / CrossDocked dataloaders and full metrics.

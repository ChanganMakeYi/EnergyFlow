from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StateLayout:
    """Layout for flattened docking state vector.

    x = [t(3), r(3), torsion(n_torsion)]
    where r is a local rotation vector (so(3) parameterization).
    """

    n_torsion: int

    @property
    def dim(self) -> int:
        return 6 + self.n_torsion


@dataclass
class DockingState:
    translation: torch.Tensor  # [B, 3]
    rotation_vec: torch.Tensor  # [B, 3]
    torsion: torch.Tensor  # [B, T]

    def flatten(self) -> torch.Tensor:
        return torch.cat([self.translation, self.rotation_vec, self.torsion], dim=-1)

    @staticmethod
    def from_flat(x: torch.Tensor, layout: StateLayout) -> "DockingState":
        if x.shape[-1] != layout.dim:
            raise ValueError(f"Expected last dim {layout.dim}, got {x.shape[-1]}.")
        return DockingState(
            translation=x[..., :3],
            rotation_vec=x[..., 3:6],
            torsion=x[..., 6:],
        )


def split_state(x: torch.Tensor, layout: StateLayout) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    state = DockingState.from_flat(x, layout)
    return state.translation, state.rotation_vec, state.torsion

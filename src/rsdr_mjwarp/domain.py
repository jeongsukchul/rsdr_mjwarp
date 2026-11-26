"""Box domain of dynamics parameters xi."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BoxDomain:
  names: tuple[str, ...]
  low: tuple[float, ...]
  high: tuple[float, ...]
  nominal: tuple[float, ...]

  @property
  def dim(self) -> int:
    return len(self.names)

  def tensors(self, device, dtype=torch.float32) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    as_t = lambda v: torch.tensor(v, device=device, dtype=dtype)
    return as_t(self.low), as_t(self.high), as_t(self.nominal)

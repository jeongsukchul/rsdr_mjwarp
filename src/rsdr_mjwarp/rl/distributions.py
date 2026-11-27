"""Tanh-squashed Gaussian policy distribution for RSL-RL (Brax ``NormalTanhDistribution``).

An add-on class: RSL-RL resolves ``distribution_cfg = {"class_name":
"rsdr_mjwarp.rl.distributions:TanhGaussianDistribution", ...}`` by import path, so RSL-RL
itself is unchanged.

As in Brax PPO (used by the JAX reference): the MLP outputs a location and a raw scale per
action dimension, std = softplus(raw) + min_std (initially softplus(0) + 0.001 = 0.694),
actions are tanh(u) with u ~ N(loc, std), so they lie in (-1, 1). log_prob includes the
tanh change of variables, and the entropy is the Gaussian entropy plus the expected
log-Jacobian of tanh at a reparameterized sample (Brax's estimate), which penalizes
saturated actions instead of letting the entropy bonus grow the std without bound.
PPO's adaptive learning rate uses the KL between the underlying Gaussians.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from rsl_rl.modules.distribution import HeteroscedasticGaussianDistribution
from torch import nn
from torch.distributions import Normal

_EPS = 1e-6


def _tanh_log_det(u: torch.Tensor) -> torch.Tensor:
  """log |d tanh(u) / du| = 2 (log 2 - u - softplus(-2u)), numerically stable."""
  return 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))


class _TanhMeanOutput(nn.Module):
  def forward(self, mlp_output: torch.Tensor) -> torch.Tensor:
    return torch.tanh(mlp_output[..., 0, :])


class TanhGaussianDistribution(HeteroscedasticGaussianDistribution):
  def __init__(self, output_dim: int, min_std: float = 0.001, init_raw_scale: float = 0.0) -> None:
    super().__init__(output_dim, init_std=1.0, std_range=(min_std, 1e6), std_type="scalar")
    self.min_std = min_std
    self.init_raw_scale = init_raw_scale

  def update(self, mlp_output: torch.Tensor) -> None:
    loc, raw = torch.unbind(mlp_output, dim=-2)
    self._distribution = Normal(loc, F.softplus(raw) + self.min_std)

  def sample(self) -> torch.Tensor:
    return torch.tanh(self._distribution.sample())  # type: ignore[union-attr]

  def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
    return torch.tanh(mlp_output[..., 0, :])

  def as_deterministic_output_module(self) -> nn.Module:
    return _TanhMeanOutput()

  def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
    a = outputs.clamp(-1.0 + _EPS, 1.0 - _EPS)
    u = torch.atanh(a)
    return (self._distribution.log_prob(u) - _tanh_log_det(u)).sum(dim=-1)  # type: ignore[union-attr]

  @property
  def entropy(self) -> torch.Tensor:
    d = self._distribution
    u = d.rsample()  # type: ignore[union-attr]
    return (d.entropy() + _tanh_log_det(u)).sum(dim=-1)  # type: ignore[union-attr]

  def init_mlp_weights(self, mlp: nn.Module) -> None:
    torch.nn.init.zeros_(mlp[-2].weight[self.output_dim :])  # type: ignore[index]
    torch.nn.init.constant_(mlp[-2].bias[self.output_dim :], self.init_raw_scale)  # type: ignore[index]

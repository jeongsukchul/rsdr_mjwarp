"""Stateful GMMVI sampler on a box domain (PyTorch port of RSDR's GMM sampler)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch

from rsdr_mjwarp.samplers.gmmvi import core


@dataclass
class GMMVIConfig:
  """Defaults are the values RSDR's gmmppo runs with (gmmvi.yaml + networks.py)."""

  num_components: int = 20
  prior_mean: float = 0.0
  prior_scale: float = 0.1  # networks.py passes 0.1; gmmvi.yaml's prior_scale is unused
  initial_l2_regularizer: float = 1e-5
  temperature: float = 1.0
  initial_kl_bound: float = 1.0  # gmmvi.yaml initial_stepsize
  weight_stepsize: float = 1.0
  min_kl_bound: float = 1e-4
  max_kl_bound: float = 1.0
  kl_bound_inc: float = 1.1
  kl_bound_dec: float = 0.9
  box_eps: float = 1e-6
  # True reproduces the reference ridge update after a failed component update
  # (min(1e-6, 10*l2), which shrinks it); False grows it by 10x instead.
  reference_failure_regularizer: bool = True
  dtype: str = "float32"
  device: str = "cpu"


class GMMVI:
  """GMMVI on ``[low, high]`` with one MORE/trust-region update per batch.

  Each ``update`` consumes exactly the batch it is given (the reference keeps a
  sample database but only ever reads the newest batch), so the batch must have
  been drawn with ``sample`` from the current state.
  """

  def __init__(
    self,
    low: torch.Tensor,
    high: torch.Tensor,
    cfg: GMMVIConfig | None = None,
    seed: int = 0,
  ):
    self.cfg = cfg or GMMVIConfig()
    self.dtype = getattr(torch, self.cfg.dtype)
    self.device = torch.device(self.cfg.device)
    low = torch.as_tensor(low, dtype=self.dtype, device=self.device)
    high = torch.as_tensor(high, dtype=self.dtype, device=self.device)
    self.box = core.TanhBox(low, high, self.cfg.box_eps)
    self.dim = low.shape[0]
    self.generator = torch.Generator(device=self.device).manual_seed(seed)
    k = self.cfg.num_components
    self.state = core.init_gmm_state(
      k,
      self.dim,
      self.cfg.prior_mean,
      self.cfg.prior_scale,
      self.generator,
      self.dtype,
      self.device,
    )
    full = lambda v: torch.full((k,), v, dtype=self.dtype, device=self.device)
    self.l2_regularizers = full(self.cfg.initial_l2_regularizer)
    self.last_etas = full(-1.0)
    self.kl_bounds = full(self.cfg.initial_kl_bound)
    self.reward_prev = full(-math.inf)
    self.reward_last = full(-math.inf)
    self.num_updates = 0
    n0 = 0
    self._prev_batch = (
      torch.zeros(n0, self.dim, dtype=self.dtype, device=self.device),
      torch.zeros(n0, dtype=self.dtype, device=self.device),
      torch.zeros(n0, dtype=torch.long, device=self.device),
    )

  # Sampling / density.

  @torch.no_grad()
  def sample(self, n: int, uniform_components: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (xi [n, D], component index [n])."""
    if uniform_components:
      return core.sample_uniform_components(self.state, n, self.box, self.generator)
    return core.sample(self.state, n, self.box, self.generator)

  @torch.no_grad()
  def log_density(self, xi: torch.Tensor) -> torch.Tensor:
    xi = xi.to(self.device, self.dtype)
    return core.log_density(self.state, xi, self.box)[0]

  def snapshot(self) -> tuple[torch.Tensor, torch.Tensor]:
    """(means, chols) of the current components, for importance weights of later updates."""
    return self.state.means.clone(), self.state.chols.clone()

  def log_volume(self) -> float:
    return float(torch.log(self.box.high - self.box.low).sum())

  # Update.

  @torch.no_grad()
  def update(
    self,
    xi: torch.Tensor,
    target_lnpdf: torch.Tensor,
    mapping: torch.Tensor,
    gen_index: torch.Tensor | None = None,
    snapshots: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
  ) -> dict[str, float]:
    """One GMMVI iteration on the batch (sampler_losses.py make_gmm_update).

    By default the batch was drawn from the current GMM. With ``snapshots`` (the
    (means, chols) of earlier GMM states, see ``snapshot``) sample i was drawn from
    ``snapshots[gen_index[i]]`` and the background density is their mixture.
    """
    xi = xi.to(self.device, self.dtype)
    target_lnpdf = target_lnpdf.to(self.device, self.dtype)
    mapping = mapping.to(self.device, torch.long)
    if gen_index is not None:
      gen_index = gen_index.to(self.device, torch.long)
    xi, target_lnpdf, mapping = self._replace_nonfinite_rows(xi, target_lnpdf, mapping)
    log_q_before = core.log_density(self.state, xi, self.box)[0]

    # Sample database: background = mixture of the components that produced the batch.
    y = self.box.inverse(xi)
    if snapshots is None:
      background = core.background_log_density(y, mapping, self.state.means, self.state.chols)
    else:
      snaps = [(m.to(self.device, self.dtype), c.to(self.device, self.dtype)) for m, c in snapshots]
      background = core.multi_background_log_density(y, mapping, gen_index, snaps)

    cfg = self.cfg
    self.kl_bounds = core.adapt_kl_bounds(
      self.kl_bounds,
      self.reward_prev,
      self.reward_last,
      cfg.kl_bound_dec,
      cfg.kl_bound_inc,
      cfg.min_kl_bound,
      cfg.max_kl_bound,
    )
    hess, grad = core.more_hessian_and_grad(
      self.state, self.l2_regularizers, xi, y, background, target_lnpdf, self.box
    )
    comp = core.update_components(
      self.state,
      hess,
      grad,
      self.kl_bounds,
      self.last_etas,
      self.l2_regularizers,
      cfg.temperature,
      cfg.initial_l2_regularizer,
      cfg.reference_failure_regularizer,
    )
    moved = core.GMMState(self.state.log_weights, comp.means, comp.chols)
    new_log_weights, rewards = core.update_weights(
      moved, xi, background, target_lnpdf, cfg.weight_stepsize, cfg.temperature, self.box
    )
    self.state = core.GMMState(new_log_weights, comp.means, comp.chols)
    self.l2_regularizers = comp.l2_regularizers
    self.last_etas = comp.etas
    self.reward_prev, self.reward_last = self.reward_last, rewards
    self.num_updates += 1

    weights = torch.exp(new_log_weights)
    return {
      "gmm/kl_to_uniform": float(log_q_before.mean()) + self.log_volume(),
      "gmm/component_success_frac": float(comp.successes.to(self.dtype).mean()),
      "gmm/component_kl_mean": float(comp.kls[comp.successes].mean()) if comp.successes.any() else -1.0,
      "gmm/kl_bound_mean": float(self.kl_bounds.mean()),
      "gmm/weight_entropy": float(-(weights * new_log_weights).sum()),
      "gmm/target_mean": float(target_lnpdf.mean()),
    }

  def _replace_nonfinite_rows(self, xi, target, mapping):
    """sample_db.add_samples keeps the previous batch's row where the new target is non-finite."""
    finite = torch.isfinite(target)
    if not bool(finite.all()):
      prev_xi, prev_target, prev_map = self._prev_batch
      if prev_xi.shape[0] != xi.shape[0]:  # first batch: the reference database starts at zeros
        prev_xi, prev_target, prev_map = (
          torch.zeros_like(xi),
          torch.zeros_like(target),
          torch.zeros_like(mapping),
        )
      xi = torch.where(finite[:, None], xi, prev_xi)
      target = torch.where(finite, target, prev_target)
      mapping = torch.where(finite, mapping, prev_map)
    self._prev_batch = (xi, target, mapping)
    return xi, target, mapping

  # Checkpointing.

  def state_dict(self) -> dict:
    return {
      "cfg": asdict(self.cfg),
      "log_weights": self.state.log_weights,
      "means": self.state.means,
      "chols": self.state.chols,
      "l2_regularizers": self.l2_regularizers,
      "last_etas": self.last_etas,
      "kl_bounds": self.kl_bounds,
      "reward_prev": self.reward_prev,
      "reward_last": self.reward_last,
      "num_updates": self.num_updates,
      "generator": self.generator.get_state(),
    }

  def load_state_dict(self, sd: dict) -> None:
    to = lambda t: torch.as_tensor(t, dtype=self.dtype, device=self.device)
    self.state = core.GMMState(to(sd["log_weights"]), to(sd["means"]), to(sd["chols"]))
    self.l2_regularizers = to(sd["l2_regularizers"])
    self.last_etas = to(sd["last_etas"])
    self.kl_bounds = to(sd["kl_bounds"])
    self.reward_prev = to(sd["reward_prev"])
    self.reward_last = to(sd["reward_last"])
    self.num_updates = int(sd["num_updates"])
    if "generator" in sd:
      self.generator.set_state(sd["generator"])

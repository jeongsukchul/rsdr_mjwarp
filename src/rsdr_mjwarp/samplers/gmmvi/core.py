"""Numerics of the RSDR GMMVI sampler, ported from the JAX reference.

Reference: risk-sensitive-domain-randomization @ 544f9ff, learning/module/gmmvi/
(gmm_setup.py, least_squares.py, ng_update.py, weight_update.py,
stepsize_update.py, sample_db.py).

Only the configuration that RSDR's ``gmmppo`` actually runs is ported:
full covariances, MORE estimator with self-normalized importance weights,
trust-region component update, direct weight update, improvement-based KL-bound
adaptation, all components active (component adaptation is disabled upstream).
The operation order of the reference is kept on purpose (e.g. the trust-region
precision is formed as ``(eta * P + R) / eta``) so that float32 results can be
compared step by step.

Every function is batched over the K mixture components (leading dimension K).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

FLOAT32_MAX = float(torch.finfo(torch.float32).max)
# weight_update.py floors the logits of its softmax at this value.
WEIGHT_LOGIT_FLOOR = -69.07


class TanhBox:
  """Maps latent ``y`` in R^D to ``xi`` in the box via ``xi = mid + half * tanh(y)``.

  ``log_det_inverse(xi)`` is ``log |dy/dxi|``, so that
  ``log q_xi(xi) = log q_y(y(xi)) + log_det_inverse(xi)`` (gmm_setup.py:407-419).
  """

  def __init__(self, low: torch.Tensor, high: torch.Tensor, eps: float = 1e-6):
    self.low = low
    self.high = high
    self.eps = eps

  def forward(self, y: torch.Tensor) -> torch.Tensor:
    return torch.tanh(y) * (self.high - self.low) / 2 + (self.low + self.high) / 2

  def _u(self, xi: torch.Tensor) -> torch.Tensor:
    u = (2 * xi - (self.low + self.high)) / (self.high - self.low)
    return torch.clamp(u, -1.0 + self.eps, 1.0 - self.eps)

  def inverse(self, xi: torch.Tensor) -> torch.Tensor:
    u = self._u(xi)
    return 0.5 * (torch.log1p(u) - torch.log1p(-u))

  def log_det_inverse(self, xi: torch.Tensor) -> torch.Tensor:
    u = self._u(xi)
    const = torch.sum(math.log(2.0) - torch.log(self.high - self.low))
    return const - torch.log1p(-(u**2)).sum(-1)


@dataclass
class GMMState:
  log_weights: torch.Tensor  # [K]
  means: torch.Tensor  # [K, D], latent space
  chols: torch.Tensor  # [K, D, D], lower Cholesky factors of the covariances

  def clone(self) -> "GMMState":
    return GMMState(self.log_weights.clone(), self.means.clone(), self.chols.clone())


def init_gmm_state(
  num_components: int,
  dim: int,
  prior_mean: float,
  prior_scale: float,
  generator: torch.Generator,
  dtype: torch.dtype,
  device: torch.device | str,
) -> GMMState:
  """Same distribution as ``_setup_initial_mixture_params`` with ``initial_cov=prior_scale**2``.

  The random draws cannot match JAX's threefry stream; tests that need the exact
  reference initialization load it from a fixture instead.
  """
  k = num_components
  means = prior_mean + prior_scale * torch.randn(
    k, dim, generator=generator, dtype=dtype, device=device
  )
  chols = (prior_scale * torch.eye(dim, dtype=dtype, device=device)).expand(k, dim, dim).clone()
  log_weights = torch.full((k,), 1.0 / k, dtype=dtype, device=device).log()
  log_weights = log_weights - torch.logsumexp(log_weights, 0)
  return GMMState(log_weights, means, chols)


def component_log_densities(state: GMMState, y: torch.Tensor) -> torch.Tensor:
  """Gaussian log densities in latent space. y: [N, D] -> [K, N]."""
  dim = y.shape[-1]
  diffs = (y[None, :, :] - state.means[:, None, :]).transpose(1, 2)  # [K, D, N]
  sqrts = torch.linalg.solve_triangular(state.chols, diffs, upper=False)
  mahalas = -0.5 * (sqrts * sqrts).sum(1)
  diag = torch.diagonal(state.chols, dim1=1, dim2=2)
  const = -0.5 * torch.log(diag.square()).sum(-1) - 0.5 * dim * math.log(2 * math.pi)
  return mahalas + const[:, None]


def log_density(
  state: GMMState, xi: torch.Tensor, box: TanhBox
) -> tuple[torch.Tensor, torch.Tensor]:
  """Box-space mixture log density [N] and latent component log densities [K, N]."""
  comp = component_log_densities(state, box.inverse(xi))
  mix = torch.logsumexp(comp + state.log_weights[:, None], 0)
  return mix + box.log_det_inverse(xi), comp


def sample(
  state: GMMState, n: int, box: TanhBox, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
  """Draws components by weight, then a Gaussian sample each (gmm_setup.py setup_sample_fn)."""
  probs = torch.softmax(state.log_weights, 0)
  comps = torch.multinomial(probs, n, replacement=True, generator=generator)
  z = torch.randn(
    n, state.means.shape[1], generator=generator, dtype=state.means.dtype, device=state.means.device
  )
  y = state.means[comps] + (state.chols[comps] @ z[..., None]).squeeze(-1)
  return box.forward(y), comps


def sample_uniform_components(
  state: GMMState, n: int, box: TanhBox, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
  """Uniform random component per sample, sorted (sample_selector.py select_samples).

  Used by the reference toy notebook, not by RSDR training.
  """
  k = state.means.shape[0]
  comps = torch.sort(
    torch.randint(0, k, (n,), generator=generator, device=state.means.device)
  ).values
  z = torch.randn(
    n, state.means.shape[1], generator=generator, dtype=state.means.dtype, device=state.means.device
  )
  y = state.means[comps] + (state.chols[comps] @ z[..., None]).squeeze(-1)
  return box.forward(y), comps


def background_log_density(
  y: torch.Tensor, mapping: torch.Tensor, means: torch.Tensor, chols: torch.Tensor
) -> torch.Tensor:
  """Sampling distribution of the batch (sample_db.py get_newest_samples).

  A mixture of the components the samples were drawn from, weighted by their
  empirical counts, using the means/chols stored when the batch was saved.
  """
  counts = torch.bincount(mapping, minlength=means.shape[0]).to(means.dtype)
  return mixture_log_density(y, counts, means, chols)


def mixture_log_density(
  y: torch.Tensor, counts: torch.Tensor, means: torch.Tensor, chols: torch.Tensor
) -> torch.Tensor:
  """log of sum_k counts_k / sum(counts) * N(y; means_k, chols_k chols_k^T)."""
  k, dim = means.shape
  log_mix = torch.log(counts / counts.sum())  # -inf for components without samples
  inv_chols = torch.linalg.inv(chols)
  proj = torch.einsum("kij,knj->kni", inv_chols, means[:, None, :] - y[None, :, :])
  const = -0.5 * dim * math.log(2 * math.pi) - torch.log(
    torch.diagonal(chols, dim1=1, dim2=2)
  ).sum(-1)
  log_pdf = const[:, None] - 0.5 * proj.square().sum(-1)
  return torch.logsumexp(log_pdf + log_mix[:, None], 0)


def safe_log_softmax(
  logits: torch.Tensor, dim: int, floor: float | None = None
) -> torch.Tensor:
  """Log-softmax over finite entries; all -inf when none is finite.

  ``floor=None`` mirrors ng_update.py, ``floor=WEIGHT_LOGIT_FLOOR`` weight_update.py.
  """
  finite = torch.isfinite(logits)
  neg_inf = torch.full_like(logits, -math.inf)
  if floor is not None:
    logits = torch.where(finite, torch.clamp(logits, min=floor), neg_inf)
  any_finite = finite.any(dim, keepdim=True)
  lse = torch.logsumexp(torch.where(finite, logits, neg_inf), dim, keepdim=True)
  return torch.where(any_finite, logits - lse, neg_inf)


def fit_quadratic(
  l2_regularizers: torch.Tensor,
  y: torch.Tensor,
  outputs: torch.Tensor,
  weights: torch.Tensor,
  means: torch.Tensor,
  chols: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Weighted ridge fit of ``outputs ~ -0.5 y'Ry + r'y + c`` per component (least_squares.py).

  Inputs are whitened by each component's mean/chol before fitting, and the
  result is mapped back. Returns R [K, D, D] and r [K, D].
  """
  k, dim = means.shape
  n = y.shape[0]
  valid = torch.isfinite(outputs)
  outputs = torch.where(valid, outputs, torch.zeros_like(outputs))
  inv_chols = torch.linalg.inv(chols)
  z = torch.einsum("knd,ked->kne", y[None, :, :] - means[:, None, :], inv_chols)
  quad = torch.cat([z[..., i : i + 1] * z[..., i:] for i in range(dim)], dim=-1)
  feats = torch.cat([quad, z, torch.ones(k, n, 1, dtype=y.dtype, device=y.device)], dim=-1)
  num_feats = feats.shape[-1]
  w = (weights * valid[None, :]).unsqueeze(-1)
  weighted = (w * feats).transpose(1, 2)  # [K, F, N]
  reg = l2_regularizers[:, None, None] * torch.eye(num_feats, dtype=y.dtype, device=y.device)
  reg[:, num_feats - 1, num_feats - 1] = 0.0  # no ridge on the bias
  lhs = weighted @ feats + reg
  rhs = weighted @ outputs[None, :, None].expand(k, n, 1)
  params = torch.linalg.solve_ex(lhs, rhs)[0].squeeze(-1)  # singular -> inf/nan, like jnp
  num_quad = dim * (dim + 1) // 2
  rows, cols = torch.triu_indices(dim, dim, device=y.device)
  qt = torch.zeros(k, dim, dim, dtype=y.dtype, device=y.device)
  qt[:, rows, cols] = params[:, :num_quad]
  quad_term = -qt - qt.transpose(1, 2)
  lin_term = params[:, num_quad : num_quad + dim]
  inv_t = inv_chols.transpose(1, 2)
  quad_term = inv_t @ quad_term @ inv_chols
  lin_term = (inv_t @ lin_term[..., None]).squeeze(-1) + (quad_term @ means[..., None]).squeeze(-1)
  return quad_term, lin_term


def more_hessian_and_grad(
  state: GMMState,
  l2_regularizers: torch.Tensor,
  xi: torch.Tensor,
  y: torch.Tensor,
  background: torch.Tensor,
  target_lnpdf: torch.Tensor,
  box: TanhBox,
) -> tuple[torch.Tensor, torch.Tensor]:
  """MORE estimate of the negated expected Hessian/gradient (ng_update.py get_more_expected_hessian_and_grad)."""
  model, comp = log_density(state, xi, box)
  log_ratios = target_lnpdf - model
  weights = torch.exp(safe_log_softmax(comp - background[None, :], dim=1))
  quad, lin = fit_quadratic(l2_regularizers, y, log_ratios, weights, state.means, state.chols)
  grad = (quad @ state.means[..., None]).squeeze(-1) - lin
  return quad, grad


def _kl(
  eta: torch.Tensor,
  old_lin: torch.Tensor,
  old_prec: torch.Tensor,
  old_inv_chol: torch.Tensor,
  reward_lin: torch.Tensor,
  reward_quad: torch.Tensor,
  kl_const: torch.Tensor,
  old_mean: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """KL(new || old) of the eta-damped update (ng_update.py _kl); eta is on linear scale."""
  e1 = eta[:, None]
  e2 = eta[:, None, None]
  new_lin = (e1 * old_lin + reward_lin) / e1
  new_prec = (e2 * old_prec + reward_quad) / e2
  chol_prec, info = torch.linalg.cholesky_ex(new_prec)
  bad = (info != 0) | torch.isnan(chol_prec).flatten(1).any(1)
  eye = torch.eye(old_mean.shape[1], dtype=old_mean.dtype, device=old_mean.device).expand_as(chol_prec)
  chol_prec = torch.where(bad[:, None, None], eye, chol_prec)
  new_mean = torch.cholesky_solve(new_lin[..., None], chol_prec).squeeze(-1)
  inv_chol_inv = torch.linalg.inv(chol_prec)
  new_logdet = -2 * torch.log(torch.diagonal(chol_prec, dim1=1, dim2=2)).sum(-1)
  trace = (inv_chol_inv @ old_inv_chol.transpose(1, 2)).square().sum((1, 2))
  maha = (old_inv_chol @ (old_mean - new_mean)[..., None]).squeeze(-1).square().sum(-1)
  kl = 0.5 * (kl_const - new_logdet + trace + maha)
  kl = torch.where(bad, torch.full_like(kl, FLOAT32_MAX), kl)
  new_mean = torch.where(bad[:, None], old_mean, new_mean)
  inv_chol_inv = torch.where(bad[:, None, None], old_inv_chol, inv_chol_inv)
  return kl, new_mean, inv_chol_inv


def bracketing_search(
  kl_bound: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, *kl_args: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Per-component bisection on log(eta) (ng_update.py _bracketing_search), vectorized over K.

  Returns (exp(lower), exp(upper)); they are equal iff the search ended on a
  KL that satisfies the bound.
  """
  eta = 0.5 * (upper + lower)
  kl = torch.full_like(lower, -1000.0)
  upper_ok = torch.zeros_like(lower, dtype=torch.bool)
  for _ in range(1000):
    diff = torch.minimum(torch.exp(upper) - torch.exp(eta), torch.exp(eta) - torch.exp(lower))
    active = (diff >= 0.1) & ((torch.abs(kl_bound - kl) >= 0.1 * kl_bound) | torch.isnan(kl))
    if not bool(active.any()):
      break
    new_kl = _kl(torch.exp(eta), *kl_args)[0]
    converged = torch.abs(kl_bound - new_kl) < 0.1 * kl_bound
    below = kl_bound > new_kl
    new_lower = torch.where(converged | ~below, eta, lower)
    new_upper = torch.where(converged | below, eta, upper)
    new_ok = torch.where(converged, upper_ok, below)
    new_eta = torch.where(converged, eta, 0.5 * (new_upper + new_lower))
    lower = torch.where(active, new_lower, lower)
    upper = torch.where(active, new_upper, upper)
    upper_ok = torch.where(active, new_ok, upper_ok)
    eta = torch.where(active, new_eta, eta)
    kl = torch.where(active, new_kl, kl)
  lower = torch.where(upper_ok, upper, lower)
  return torch.exp(lower), torch.exp(upper)


@dataclass
class ComponentUpdate:
  means: torch.Tensor
  chols: torch.Tensor
  l2_regularizers: torch.Tensor
  etas: torch.Tensor  # eta on success, -1 on failure (stored as last_log_etas upstream)
  kls: torch.Tensor  # KL on success, -1 on failure
  successes: torch.Tensor


def update_components(
  state: GMMState,
  expected_hessian_neg: torch.Tensor,
  expected_grad_neg: torch.Tensor,
  kl_bounds: torch.Tensor,
  last_etas: torch.Tensor,
  l2_regularizers: torch.Tensor,
  temperature: float,
  initial_regularizer: float,
  reference_failure_regularizer: bool = True,
) -> ComponentUpdate:
  """Trust-region natural-gradient step per component (ng_update.py apply_ng_update)."""
  dim = state.means.shape[1]
  old_mean, old_chol = state.means, state.chols
  reward_quad = expected_hessian_neg
  reward_lin = (reward_quad @ old_mean[..., None]).squeeze(-1) - expected_grad_neg
  old_logdet = 2 * torch.log(torch.diagonal(old_chol, dim1=1, dim2=2)).sum(-1)
  old_inv_chol = torch.linalg.inv(old_chol)
  old_prec = old_inv_chol.transpose(1, 2) @ old_inv_chol
  old_lin = (old_prec @ old_mean[..., None]).squeeze(-1)
  kl_const = old_logdet - dim
  kl_args = (old_lin, old_prec, old_inv_chol, reward_lin, reward_quad, kl_const, old_mean)

  has_eta = last_etas >= 0
  log_last = torch.log(torch.where(has_eta, last_etas, torch.ones_like(last_etas)))
  lower = torch.where(has_eta, torch.clamp(log_last - 3, min=0.0), torch.full_like(last_etas, -20.0))
  upper = torch.where(has_eta, log_last + 3, torch.full_like(last_etas, 80.0))
  new_lower, new_upper = bracketing_search(kl_bounds, lower, upper, *kl_args)

  eta = torch.clamp(new_lower, min=temperature)
  kl, new_mean, inv_chol_inv = _kl(eta, *kl_args)
  new_chol, info = torch.linalg.cholesky_ex(inv_chol_inv.transpose(1, 2) @ inv_chol_inv)
  chol_ok = (info == 0) & ~torch.isnan(new_chol).flatten(1).any(1)
  success = (new_lower == new_upper) & (kl < FLOAT32_MAX) & chol_ok

  if reference_failure_regularizer:
    # Reference behaviour: jnp.minimum(1e-6, 10 * l2) shrinks the ridge after a failure.
    failed_l2 = torch.clamp(10 * l2_regularizers, max=1e-6)
  else:
    failed_l2 = 10 * l2_regularizers
  return ComponentUpdate(
    means=torch.where(success[:, None], new_mean, old_mean),
    chols=torch.where(success[:, None, None], new_chol, old_chol),
    l2_regularizers=torch.where(
      success, torch.clamp(0.5 * l2_regularizers, min=initial_regularizer), failed_l2
    ),
    etas=torch.where(success, eta, torch.full_like(eta, -1.0)),
    kls=torch.where(success, kl, torch.full_like(kl, -1.0)),
    successes=success,
  )


def update_weights(
  state: GMMState,
  xi: torch.Tensor,
  background: torch.Tensor,
  target_lnpdf: torch.Tensor,
  stepsize: float,
  temperature: float,
  box: TanhBox,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Direct weight update (weight_update.py); ``state`` already has the new components.

  Returns the new log weights and the per-component rewards stored in the
  reward history (computed with the old weights).
  """
  model, comp = log_density(state, xi, box)
  log_ratios = target_lnpdf - temperature * model
  finite = torch.isfinite(log_ratios)
  log_ratios = torch.where(finite, log_ratios, torch.zeros_like(log_ratios))
  log_iw = safe_log_softmax(comp - background[None, :], dim=1, floor=WEIGHT_LOGIT_FLOOR)
  expected = (torch.exp(log_iw) * finite[None, :]) @ log_ratios
  rewards = temperature * state.log_weights + expected
  if state.log_weights.shape[0] <= 1:
    return state.log_weights, rewards
  new = safe_log_softmax(
    state.log_weights + stepsize / temperature * expected, dim=0, floor=WEIGHT_LOGIT_FLOOR
  )
  return new - torch.logsumexp(new, 0), rewards


def adapt_kl_bounds(
  kl_bounds: torch.Tensor,
  reward_prev: torch.Tensor,
  reward_last: torch.Tensor,
  dec: float,
  inc: float,
  min_bound: float,
  max_bound: float,
) -> torch.Tensor:
  """Improvement-based per-component KL bound (stepsize_update.py update_component_stepsize_adaptive)."""
  decrease = reward_prev >= reward_last
  return torch.where(
    decrease, torch.clamp(dec * kl_bounds, min=min_bound), torch.clamp(inc * kl_bounds, max=max_bound)
  )


def multi_background_log_density(
  y: torch.Tensor, mapping: torch.Tensor, gen_index: torch.Tensor, snapshots: list[tuple[torch.Tensor, torch.Tensor]]
) -> torch.Tensor:
  """Sampling density of a batch drawn from several GMM states (GMMVI sample reuse).

  Sample i came from component mapping[i] of the GMM stored in snapshots[gen_index[i]].
  The batch density is the count-weighted mixture over all (state, component) pairs:
  sum_g n_g / N * background_g(y), each background_g as in background_log_density.
  """
  n = y.shape[0]
  terms = []
  for g, (means, chols) in enumerate(snapshots):
    sel = gen_index == g
    n_g = int(sel.sum())
    if n_g == 0:
      continue
    counts = torch.bincount(mapping[sel], minlength=means.shape[0]).to(means.dtype)
    terms.append(math.log(n_g / n) + mixture_log_density(y, counts, means, chols))
  return torch.logsumexp(torch.stack(terms), 0)

"""Unit tests of the GMMVI numerics (CPU, float64 unless noted)."""

import math

import pytest
import torch

from rsdr_mjwarp.samplers.gmmvi import core
from rsdr_mjwarp.samplers.gmmvi.sampler import GMMVI, GMMVIConfig
from rsdr_mjwarp.samplers.toy_targets import grid_cell_centers

F64 = torch.float64


def _random_state(k=4, d=2, seed=0, dtype=F64):
  g = torch.Generator().manual_seed(seed)
  a = torch.randn(k, d, d, generator=g, dtype=dtype)
  covs = a @ a.transpose(1, 2) + 0.3 * torch.eye(d, dtype=dtype)
  log_w = torch.log_softmax(torch.randn(k, generator=g, dtype=dtype), 0)
  return core.GMMState(log_w, torch.randn(k, d, generator=g, dtype=dtype), torch.linalg.cholesky(covs))


def _box(dtype=F64):
  return core.TanhBox(torch.tensor([0.01, -12.0], dtype=dtype), torch.tensor([30.0, 0.0], dtype=dtype))


def test_tanh_box_roundtrip_and_log_det():
  box = _box()
  y = torch.randn(64, 2, dtype=F64).clamp(-3, 3)
  xi = box.forward(y)
  assert torch.all(xi >= box.low) and torch.all(xi <= box.high)
  torch.testing.assert_close(box.inverse(xi), y, rtol=1e-6, atol=1e-6)
  for p in xi[:8]:
    jac = torch.autograd.functional.jacobian(box.inverse, p)
    torch.testing.assert_close(box.log_det_inverse(p), torch.logdet(jac), rtol=1e-8, atol=1e-8)


def test_mixture_log_density_matches_torch_distributions():
  state, box = _random_state(), _box()
  mix = torch.distributions.MixtureSameFamily(
    torch.distributions.Categorical(logits=state.log_weights),
    torch.distributions.MultivariateNormal(state.means, scale_tril=state.chols),
  )
  xi = box.forward(torch.randn(256, 2, dtype=F64))
  expected = mix.log_prob(box.inverse(xi)) + box.log_det_inverse(xi)
  torch.testing.assert_close(core.log_density(state, xi, box)[0], expected, rtol=1e-10, atol=1e-10)


def test_box_density_integrates_to_one():
  # Narrow latent components keep the tanh-boundary mass small enough for a grid check.
  state = core.GMMState(
    torch.log(torch.tensor([0.3, 0.7], dtype=F64)),
    torch.tensor([[-0.5, 0.2], [0.8, -0.4]], dtype=F64),
    torch.stack([0.3 * torch.eye(2, dtype=F64), 0.2 * torch.eye(2, dtype=F64)]),
  )
  box = _box()
  pts, area = grid_cell_centers(box.low, box.high, 600)
  total = torch.exp(core.log_density(state, pts, box)[0]).sum() * area
  assert abs(float(total) - 1.0) < 2e-3


def test_fit_quadratic_recovers_exact_quadratic():
  g = torch.Generator().manual_seed(1)
  k, d, n = 3, 2, 500
  a = torch.randn(d, d, generator=g, dtype=F64)
  r_true = a @ a.T + torch.eye(d, dtype=F64)
  lin_true = torch.randn(d, generator=g, dtype=F64)
  y = torch.randn(n, d, generator=g, dtype=F64)
  outputs = -0.5 * torch.einsum("ni,ij,nj->n", y, r_true, y) + y @ lin_true + 0.7
  state = _random_state(k=k)
  quad, lin = core.fit_quadratic(
    torch.full((k,), 1e-12, dtype=F64), y, outputs, torch.full((k, n), 1.0 / n, dtype=F64),
    state.means, state.chols,
  )
  for i in range(k):
    torch.testing.assert_close(quad[i], r_true, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(lin[i], lin_true, rtol=1e-6, atol=1e-6)


def test_fit_quadratic_ignores_nonfinite_outputs():
  g = torch.Generator().manual_seed(2)
  y = torch.randn(200, 2, generator=g, dtype=F64)
  outputs = -0.5 * (y**2).sum(-1)
  state = _random_state(k=1)
  w = torch.full((1, 200), 1 / 200, dtype=F64)
  ref = core.fit_quadratic(torch.full((1,), 1e-12, dtype=F64), y, outputs, w, state.means, state.chols)
  outputs_bad = outputs.clone()
  outputs_bad[::7] = -math.inf
  got = core.fit_quadratic(torch.full((1,), 1e-12, dtype=F64), y, outputs_bad, w, state.means, state.chols)
  torch.testing.assert_close(got[0], ref[0], rtol=1e-6, atol=1e-6)


def _component_inputs(state, scale):
  k, d = state.means.shape
  g = torch.Generator().manual_seed(3)
  a = torch.randn(k, d, d, generator=g, dtype=F64)
  hess = scale * (a @ a.transpose(1, 2) + torch.eye(d, dtype=F64))
  grad = scale * torch.randn(k, d, generator=g, dtype=F64)
  return hess, grad


@pytest.mark.parametrize("bound", [1e-3, 1e-2, 0.1, 1.0])
def test_trust_region_respects_kl_bound(bound):
  state = _random_state(k=5)
  hess, grad = _component_inputs(state, scale=50.0)  # far outside the bound at eta=1
  k = state.means.shape[0]
  upd = core.update_components(
    state, hess, grad, torch.full((k,), bound, dtype=F64), torch.full((k,), -1.0, dtype=F64),
    torch.full((k,), 1e-5, dtype=F64), temperature=1.0, initial_regularizer=1e-5,
  )
  assert bool(upd.successes.all())
  assert torch.all(upd.kls <= 1.1 * bound + 1e-9)
  assert torch.all(upd.etas >= 1.0)
  # The reported KL is the KL of the stored new component.
  for i in range(k):
    new = torch.distributions.MultivariateNormal(upd.means[i], scale_tril=upd.chols[i])
    old = torch.distributions.MultivariateNormal(state.means[i], scale_tril=state.chols[i])
    torch.testing.assert_close(torch.distributions.kl_divergence(new, old), upd.kls[i], rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("scale", [1e-3, 1.0, 50.0])
def test_trust_region_update_formula(scale):
  """Accepted components satisfy P_new = P_old + R/eta and P_new mu_new = P_old mu_old + r/eta."""
  state = _random_state(k=5)
  hess, grad = _component_inputs(state, scale=scale)
  k = 5
  upd = core.update_components(
    state, hess, grad, torch.full((k,), 0.1, dtype=F64), torch.full((k,), -1.0, dtype=F64),
    torch.full((k,), 1e-5, dtype=F64), temperature=1.0, initial_regularizer=1e-5,
  )
  assert bool(upd.successes.any())
  old_prec = torch.cholesky_inverse(state.chols)
  new_prec = torch.cholesky_inverse(upd.chols)
  lin = (hess @ state.means[..., None]).squeeze(-1) - grad
  for i in torch.nonzero(upd.successes).flatten().tolist():
    eta = upd.etas[i]
    torch.testing.assert_close(new_prec[i], old_prec[i] + hess[i] / eta, rtol=1e-8, atol=1e-8)
    torch.testing.assert_close(
      new_prec[i] @ upd.means[i], old_prec[i] @ state.means[i] + lin[i] / eta, rtol=1e-8, atol=1e-8
    )


def test_first_search_stops_on_absolute_eta_width():
  """Reference quirk: with a loose bound the first bisection ends at eta = e^5, not at a full step.

  From [-20, 80] the midpoints are 30 and 5; at 5 the KL is still below the bound,
  the next midpoint is -7.5 and exp(-7.5) - exp(-20) < 0.1 stops the loop.
  """
  state = _random_state(k=3)
  hess, grad = _component_inputs(state, scale=1e-3)
  k = 3
  upd = core.update_components(
    state, hess, grad, torch.full((k,), 1.0, dtype=F64), torch.full((k,), -1.0, dtype=F64),
    torch.full((k,), 1e-5, dtype=F64), temperature=1.0, initial_regularizer=1e-5,
  )
  assert bool(upd.successes.all())
  torch.testing.assert_close(upd.etas, torch.full((k,), math.exp(5.0), dtype=F64))


def test_failed_update_keeps_component_and_reference_regularizer():
  state = _random_state(k=2)
  k = 2
  hess = torch.full((k, 2, 2), math.nan, dtype=F64)  # e.g. a singular regression
  grad = torch.zeros(k, 2, dtype=F64)
  l2 = torch.full((k,), 1e-5, dtype=F64)
  upd = core.update_components(
    state, hess, grad, torch.full((k,), 1e-4, dtype=F64), torch.full((k,), -1.0, dtype=F64),
    l2, temperature=1.0, initial_regularizer=1e-5,
  )
  assert not bool(upd.successes.any())
  torch.testing.assert_close(upd.means, state.means)
  torch.testing.assert_close(upd.chols, state.chols)
  torch.testing.assert_close(upd.etas, torch.full((k,), -1.0, dtype=F64))
  torch.testing.assert_close(upd.l2_regularizers, torch.full((k,), 1e-6, dtype=F64))


def test_weight_update_normalized_and_stepsize_zero_is_identity():
  state, box = _random_state(k=4), _box()
  xi = box.forward(torch.randn(128, 2, dtype=F64))
  y = box.inverse(xi)
  bg = core.background_log_density(y, torch.randint(0, 4, (128,)), state.means, state.chols)
  target = torch.randn(128, dtype=F64)
  new_lw, rewards = core.update_weights(state, xi, bg, target, 1.0, 1.0, box)
  assert abs(float(torch.logsumexp(new_lw, 0))) < 1e-12
  same, _ = core.update_weights(state, xi, bg, target, 0.0, 1.0, box)
  torch.testing.assert_close(same, state.log_weights)
  assert rewards.shape == (4,)


def test_kl_bound_adaptation_rule():
  b = torch.tensor([1.0, 1.0, 1e-4, 0.5], dtype=F64)
  prev = torch.tensor([-math.inf, 1.0, 2.0, 0.0], dtype=F64)
  last = torch.tensor([-math.inf, 2.0, 1.0, 1.0], dtype=F64)
  got = core.adapt_kl_bounds(b, prev, last, 0.9, 1.1, 1e-4, 1.0)
  torch.testing.assert_close(got, torch.tensor([0.9, 1.0, 1e-4, 0.55], dtype=F64))


def test_safe_log_softmax_edge_cases():
  x = torch.tensor([[-math.inf, -math.inf], [0.0, -100.0]], dtype=F64)
  out = core.safe_log_softmax(x, dim=1)
  assert torch.isneginf(out[0]).all()
  torch.testing.assert_close(torch.logsumexp(out[1], 0), torch.tensor(0.0, dtype=F64))
  floored = core.safe_log_softmax(x, dim=1, floor=core.WEIGHT_LOGIT_FLOOR)
  torch.testing.assert_close(floored[1, 1] - floored[1, 0], torch.tensor(-69.07, dtype=F64))


def test_sampler_update_and_checkpoint_roundtrip():
  low, high = torch.tensor([0.01, -12.0]), torch.tensor([30.0, 0.0])
  g = GMMVI(low, high, GMMVIConfig(), seed=0)
  xi, comps = g.sample(1024)
  assert xi.shape == (1024, 2) and torch.all(xi >= low) and torch.all(xi <= high)
  log_target = -10.0 * (0.05 + 0.9 * torch.exp(-1.5 * ((xi[:, 0] / 30) ** 2 + (xi[:, 1] / 12) ** 2)))
  info = g.update(xi, log_target, comps)
  assert g.num_updates == 1 and math.isfinite(info["gmm/kl_to_uniform"])
  clone = GMMVI(low, high, GMMVIConfig(), seed=123)
  clone.load_state_dict(g.state_dict())
  torch.testing.assert_close(clone.sample(16)[0], g.sample(16)[0])

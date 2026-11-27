import torch
from torch.distributions import Normal, TransformedDistribution
from torch.distributions.transforms import TanhTransform

from rsdr_mjwarp.rl.distributions import TanhGaussianDistribution


def _dist(batch=64, dim=3, seed=0):
  g = torch.Generator().manual_seed(seed)
  d = TanhGaussianDistribution(dim)
  out = torch.stack([torch.randn(batch, dim, generator=g), torch.randn(batch, dim, generator=g)], dim=-2)
  d.update(out)
  return d, out


def test_samples_are_pre_squash_and_deterministic_is_loc():
  d, out = _dist()
  u = d.sample()
  assert u.shape == (64, 3)
  assert torch.equal(d.deterministic_output(out), out[..., 0, :])
  assert torch.equal(d.as_deterministic_output_module()(out), out[..., 0, :])


def test_log_prob_is_density_of_tanh_u():
  d, out = _dist()
  loc, raw = out.unbind(-2)
  base = Normal(loc, torch.nn.functional.softplus(raw) + 0.001)
  ref = TransformedDistribution(base, [TanhTransform()])
  u = base.sample().clamp(-3, 3)
  assert torch.allclose(d.log_prob(u), ref.log_prob(torch.tanh(u)).sum(-1), atol=1e-3)


def test_saturated_samples_keep_a_finite_ratio():
  # u far in the tail (tanh(u) == 1 in float32) must give finite log-probs.
  d = TanhGaussianDistribution(1)
  d.update(torch.tensor([[[12.0], [-5.0]]]))
  u = torch.tensor([[12.5]])
  assert torch.isfinite(d.log_prob(u)).all()


def test_initial_std_is_brax_default_and_entropy_finite():
  d = TanhGaussianDistribution(2)
  d.update(torch.zeros(5, 2, 2))
  assert torch.allclose(d.std, torch.full((5, 2), 0.6941), atol=1e-4)
  assert torch.isfinite(d.entropy).all()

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


def test_samples_bounded_and_deterministic_is_tanh_mean():
  d, out = _dist()
  a = d.sample()
  assert a.shape == (64, 3) and bool((a.abs() < 1).all())
  assert torch.allclose(d.deterministic_output(out), torch.tanh(out[..., 0, :]))
  assert torch.allclose(d.as_deterministic_output_module()(out), torch.tanh(out[..., 0, :]))


def test_log_prob_matches_torch_transformed_distribution():
  d, out = _dist()
  loc, raw = out.unbind(-2)
  ref = TransformedDistribution(Normal(loc, torch.nn.functional.softplus(raw) + 0.001), [TanhTransform()])
  a = ref.sample().clamp(-0.999, 0.999)
  assert torch.allclose(d.log_prob(a), ref.log_prob(a).sum(-1), atol=1e-4)


def test_initial_std_is_brax_default_and_entropy_finite():
  d = TanhGaussianDistribution(2)
  d.update(torch.zeros(5, 2, 2))
  assert torch.allclose(d.std, torch.full((5, 2), 0.6941), atol=1e-4)
  assert torch.isfinite(d.entropy).all()

import numpy as np
import torch

from rsdr_mjwarp.evaluation.evaluator import cost_stats
from rsdr_mjwarp.safe.ppo import discounted_gae


def _rsl_rl_gae(rewards, values, dones, last_values, gamma, lam):
  """The loop of rsl_rl.algorithms.PPO.compute_returns (5.5.2), copied for comparison."""
  T = rewards.shape[0]
  returns = torch.zeros_like(rewards)
  advantage = 0
  for step in reversed(range(T)):
    next_values = last_values if step == T - 1 else values[step + 1]
    nt = 1.0 - dones[step].float()
    delta = rewards[step] + nt * gamma * next_values - values[step]
    advantage = delta + nt * gamma * lam * advantage
    returns[step] = advantage + values[step]
  return returns, returns - values


def test_gae_matches_rsl_rl_with_hard_dones():
  g = torch.Generator().manual_seed(0)
  T, N = 24, 16
  r, v = torch.randn(T, N, 1, generator=g), torch.randn(T, N, 1, generator=g)
  last = torch.randn(N, 1, generator=g)
  d = (torch.rand(T, N, 1, generator=g) < 0.1).byte()
  ref = _rsl_rl_gae(r, v, d, last, 0.99, 0.95)
  out = discounted_gae(r, v, last, 1.0 - d.float(), 0.99, 0.95)
  for a, b in zip(out, ref):
    assert torch.allclose(a, b, atol=1e-6)


def test_soft_continuation_scales_the_future():
  # One step, continuation c: return = r + c * gamma * V_last.
  r, v, last = torch.tensor([[[1.0]]]), torch.tensor([[[0.0]]]), torch.tensor([[2.0]])
  for c in (0.0, 0.5, 1.0):
    ret, _ = discounted_gae(r, v, last, torch.tensor([[[c]]]), 0.9, 0.95)
    assert torch.isclose(ret[0, 0, 0], torch.tensor(1.0 + c * 0.9 * 2.0))


def test_cost_stats_worst_is_high_cost():
  costs = np.zeros((2, 20, 1), np.float32)
  costs[:, 0, 0] = 10.0  # one bad xi
  costs[0, 1, 0] = 3.0  # violation in one seed only
  s = cost_stats(costs, ("keepout",), (5.0,))
  assert s["cost_keepout_max"] == 10.0
  assert s["cost_keepout_cvar10"] == (10.0 + 1.5) / 2  # top 2 of 20 xi
  assert np.isclose(s["violation_keepout_mean"], (1.0 + 0.5) / 20)
  assert np.isclose(s["over_budget_keepout_mean"], 1.0 / 20)


def test_dual_beta_gmmvi_matches_gym_f1_rules():
  import math

  import torch

  from rsdr_mjwarp.domain import BoxDomain
  from rsdr_mjwarp.samplers.base import DualBetaGMMVI

  dom = BoxDomain(names=("a", "b"), low=(0.0, 0.0), high=(1.0, 1.0), nominal=(0.5, 0.5))
  # Cost mode, their base.yaml: log update, lr 0.05, EMA decay 0.5, clip 0.05, budget 0.
  s = DualBetaGMMVI(dom, seed=0, mode="cost", initial_beta=1.0, budget=0.0, score_scale=20.0)
  infos = []
  for _ in range(5):
    xi, aux = s.sample(256)
    infos.append(s.update(xi, xi[:, 0], aux))  # episode cost ~0.5, higher at large a
  # EMA of ~0.5 > budget 0: the 0.05 clip binds, beta grows by exp(0.05 * 0.05) per update.
  assert math.isclose(s.beta, math.exp(5 * 0.0025), rel_tol=1e-6)
  assert infos[0]["sampler/cost_target_beta_used"] == 1.0
  assert math.isclose(infos[0]["sampler/cost_effective_raw_beta_used"], 20.0)
  assert math.isclose(infos[1]["sampler/cost_target_beta_used"], infos[0]["sampler/cost_beta"])
  assert math.isclose(infos[0]["sampler/cost_ema"], 0.5 * infos[0]["sampler/cost_value"], rel_tol=1e-6)  # ema_0 = budget
  # Under budget: beta shrinks; zero violation: beta holds.
  u = DualBetaGMMVI(dom, seed=0, mode="cost", initial_beta=1.0, budget=10.0)
  xi, aux = u.sample(256)
  u.update(xi, torch.zeros(256), aux)
  assert math.isclose(u.beta, math.exp(-0.0025), rel_tol=1e-6)
  z = DualBetaGMMVI(dom, seed=0, mode="cost", initial_beta=1.0, budget=0.0)
  xi, aux = z.sample(256)
  z.update(xi, torch.zeros(256), aux)
  assert z.beta == 1.0
  # Mass moves to the high-cost side.
  for _ in range(30):
    xi, aux = s.sample(256)
    s.update(xi, xi[:, 0], aux)
  assert float(s.sample(4096)[0][:, 0].mean()) > 0.55
  t = DualBetaGMMVI(dom, seed=1, mode="cost")
  t.load_state_dict(s.state_dict())
  assert t.beta == s.beta and t.ema == s.ema and t.dual == s.dual
  # Reward mode: KL(q || U) above the radius raises lambda (linear), i.e. |beta| shrinks.
  r = DualBetaGMMVI(dom, seed=0, mode="reward", initial_beta=-20.0, budget=0.1, dual_lr=1e-3, dual_update="linear",
                    ema_decay=0.9, violation_clip=0.025)
  xi, aux = r.sample(256)
  info = r.update(xi, torch.rand(256), aux)
  assert info["sampler/reward_value"] > 0.1  # the initial GMM is narrow
  assert math.isclose(r.dual, 0.05 + 1e-3 * 0.025, rel_tol=1e-6) and r.beta < 0 and abs(r.beta) < 20.0


def test_dual_beta_gmmvi_normalized_cost():
  import math

  import torch

  from rsdr_mjwarp.domain import BoxDomain
  from rsdr_mjwarp.samplers.base import DualBetaGMMVI

  dom = BoxDomain(names=("a", "b"), low=(0.0, 0.0), high=(1.0, 1.0), nominal=(0.5, 0.5))
  # Same log target as the raw sampler with beta 1 on C: beta -2 on J = -C / 2.
  raw = DualBetaGMMVI(dom, seed=0, mode="cost", initial_beta=1.0, budget=2.0, score_scale=1.0)
  nrm = DualBetaGMMVI(dom, seed=0, mode="cost", initial_beta=-2.0, budget=2.0, score_scale=1.0, normalize=True,
                      dual_lr=0.1, violation_clip=0.5)
  xi, aux = raw.sample(256)
  xi2, aux2 = nrm.sample(256)
  assert torch.equal(xi, xi2)
  i_raw = raw.update(xi, 4 * xi[:, 0], aux)
  info = nrm.update(xi2, 4 * xi2[:, 0], aux2)
  assert torch.allclose(raw.sample(512)[0], nrm.sample(512)[0])
  assert info["sampler/cost_target_beta_used"] == -2.0
  assert math.isclose(info["sampler/cost_effective_raw_beta_used"], -i_raw["sampler/cost_effective_raw_beta_used"])
  # Relative violation, inside the clip band: C = 3, budget 2 -> value 1.5, ema 1.25,
  # violation 0.25 -> |beta| grows by exp(0.1 * 0.25).
  u = DualBetaGMMVI(dom, seed=0, mode="cost", initial_beta=-2.0, budget=2.0, normalize=True, dual_lr=0.1,
                    violation_clip=0.5)
  xi, aux = u.sample(256)
  info = u.update(xi, torch.full((256,), 3.0), aux)
  assert math.isclose(info["sampler/cost_value"], 1.5, rel_tol=1e-6) and info["sampler/cost_budget"] == 1.0
  assert math.isclose(info["sampler/cost_budget_violation"], 0.25, rel_tol=1e-6)
  assert math.isclose(u.beta, -2.0 * math.exp(0.025), rel_tol=1e-6)
  # Well under budget: clipped at -0.5, |beta| shrinks by exp(-0.05).
  xi, aux = u.sample(256)
  u.update(xi, torch.zeros(256), aux)  # ema 0.625 -> violation -0.375
  xi, aux = u.sample(256)
  info = u.update(xi, torch.zeros(256), aux)  # ema 0.3125 -> clip -0.5
  assert info["sampler/cost_budget_violation"] == -0.5


def test_cost_rate_budget_is_per_step():
  from rsdr_mjwarp.domain import BoxDomain
  from rsdr_mjwarp.rl.config import RsdrCfg
  from rsdr_mjwarp.rl.runner import make_sampler

  dom = BoxDomain(names=("a",), low=(0.0,), high=(1.0,), nominal=(0.5,))
  cfg = RsdrCfg(sampler="gmmvi_cost", sampler_score="cost_rate", eval_cost_limits=(5.0, 1.0), cost_normalize=True,
                cost_beta_init=-6.0, gmmvi_device="cpu")
  s = make_sampler(cfg, dom, episode_length=300)
  assert abs(s.budget - 6.0 / 300) < 1e-12 and abs(s.ema - 1.0) < 1e-12
  import pytest
  with pytest.raises(ValueError):
    make_sampler(cfg, dom)


def test_xi_multiplier_dual_step_separates_xi():
  """Functional dual step: lambda(xi) grows where E[C | xi] > d and goes to 0 elsewhere."""
  from rsdr_mjwarp.safe.ppo import PPOLagrangian, XiMultiplier

  torch.manual_seed(0)
  alg = PPOLagrangian.__new__(PPOLagrangian)
  alg.cost_names = ("drop",)
  alg.cost_limits = torch.tensor([5.0])
  alg.lagrangian_lr = 0.1
  alg.lagrangian_violation_clip = None
  alg.lagrangian_xi_fit_steps = 200
  alg.xi_multiplier = XiMultiplier(1, 1, (32, 32), init=1.0, lambda_max=100.0)
  alg.xi_optimizer = torch.optim.Adam(alg.xi_multiplier.parameters(), lr=1e-2)
  probe = torch.tensor([[-0.75], [0.75]])
  assert torch.allclose(alg.xi_multiplier(probe), torch.ones(2, 1))  # starts constant at init
  for _ in range(30):
    xi = torch.rand(512, 1) * 2 - 1
    cost = torch.where(xi > 0, 8.0, 2.0) + torch.randn(512, 1)  # over budget only for xi > 0
    alg._finished_eps = [(xi, cost)]
    out = alg._update_xi_multiplier()
  lam = alg.xi_multiplier(probe).flatten()
  assert lam[0] < 0.05  # slack side: 1 - 30 * 0.1 * 3 < 0 -> projected to 0
  assert 8.0 < lam[1] < 11.0  # violated side: 1 + 30 * 0.1 * 3 = 10
  assert 0.4 < out["lambda_xi_above_0.1/drop"] < 0.6


def test_delayed_sampler_starts_uniform_then_inner():
  from rsdr_mjwarp.domain import BoxDomain
  from rsdr_mjwarp.rl.config import RsdrCfg
  from rsdr_mjwarp.rl.runner import make_sampler
  from rsdr_mjwarp.rl.vecenv import RsdrVecEnv
  from rsdr_mjwarp.samplers.base import DelayedSampler

  dom = BoxDomain(names=("a", "b"), low=(0.0, 0.0), high=(2.0, 1.0), nominal=(0.5, 0.5))
  cfg = RsdrCfg(sampler="gmmvi_cost", sampler_score="cost_rate", eval_cost_limits=(5.0, 1.0), cost_normalize=True,
                cost_beta_init=-6.0, gmmvi_device="cpu", sampler_start_iteration=10,
                schedule="per_episode", per_episode_max_lag=1)
  s = make_sampler(cfg, dom, episode_length=300)
  assert isinstance(s, DelayedSampler) and not s.active
  gmm0 = [t.clone() for t in s.inner.snapshot()]
  xi, aux = s.sample(64)
  assert aux is None and (xi[:, 0] <= 2.0).all()
  assert s.update(xi, torch.rand(64), aux) == {} and s.dual == s.inner.dual  # no-op, attributes delegated
  assert torch.allclose(s.log_density(xi), torch.full((64,), -float(np.log(2.0))))
  assert all(torch.equal(a, b) for a, b in zip(gmm0, s.inner.snapshot()))

  # Activation inside RsdrVecEnv (per_episode): earlier generations become unusable.
  env = RsdrVecEnv.__new__(RsdrVecEnv)
  env.rsdr_cfg, env.sampler, env.num_envs, env.device = cfg, s, 8, "cpu"
  env.generation, env._snapshots = 3, {}
  env._finished, env._num_finished = [("stale",)], 5
  env._pending_aux = torch.full((8,), -1, dtype=torch.long)
  env._pending_gen = torch.zeros(8, dtype=torch.long)
  env._all = torch.arange(8)
  env._log_uniform = -float(np.log(2.0))
  env._pending_logq = torch.zeros(8)
  pending = {}

  class _State:
    def set_pending(self, xi, ids):
      pending["xi"] = xi

  env.state = _State()
  env.activate_sampler()
  assert s.active and env.generation == 5 and env._finished == [] and env._num_finished == 0
  assert set(env._snapshots) == {5} and (env._pending_gen == 5).all()
  assert (env._pending_aux >= 0).all()  # drawn from the GMM (component ids)
  assert torch.allclose(env._pending_logq, s.log_density(pending["xi"]))  # density of the drawing state
  # An episode started before activation (gen <= 3) fails `gen >= generation - max_lag`.
  assert 3 < env.generation - cfg.per_episode_max_lag
  sd = s.state_dict()
  s2 = make_sampler(cfg, dom, episode_length=300)
  s2.load_state_dict(sd)
  assert s2.active


def test_importance_weighted_constraint_recovers_uniform_mean():
  """J_c with w = U/q over finished episodes estimates E_U[C], not E_q[C]."""
  from rsdr_mjwarp.safe.ppo import CostPPO

  torch.manual_seed(0)
  alg = CostPPO.__new__(CostPPO)
  n = 20000
  # xi in [0, 1]; q puts 80% of the mass on [0.5, 1] where the cost is 10 (0 elsewhere).
  hi = torch.rand(n) < 0.8
  xi = torch.where(hi, 0.5 + 0.5 * torch.rand(n), 0.5 * torch.rand(n))
  q = torch.where(xi >= 0.5, 1.6, 0.4)
  cost = torch.where(xi >= 0.5, 10.0, 0.0)[:, None]
  alg.lagrangian_min_episodes = 1
  alg.device = "cpu"
  alg.costs = torch.zeros(1, n, 1)
  alg.storage = type("S", (), {"step": 0})()
  alg.episode_cost = torch.zeros(n, 1)
  alg._finished_sum = torch.zeros(1)
  alg._finished_count, alg._finished_wsum = 0, 0.0
  alg._xi_step = None
  alg._w_step = 1.0 / q  # U = 1 on [0, 1]
  alg._record_costs({"cost": cost}, torch.ones(n))
  assert abs(float(alg._take_finished()[0]) - 5.0) < 0.15  # E_U[C] = 5 (E_q[C] = 8)
  alg._w_step = None
  alg._record_costs({"cost": cost}, torch.ones(n))
  assert abs(float(alg._take_finished()[0]) - 8.0) < 0.15


def test_dual_beta_gmmvi_score_clip_caps_target_not_dual():
  import math

  import pytest
  import torch

  from rsdr_mjwarp.domain import BoxDomain
  from rsdr_mjwarp.samplers.base import DualBetaGMMVI

  dom = BoxDomain(names=("a", "b"), low=(0.0, 0.0), high=(1.0, 1.0), nominal=(0.5, 0.5))
  s = DualBetaGMMVI(dom, seed=0, mode="cost", initial_beta=-2.0, budget=2.0, score_scale=3.0, normalize=True,
                    dual_lr=0.1, violation_clip=0.5, score_clip=1.0)
  seen = {}
  inner = s.gmmvi.update

  def spy(xi, target, aux, **kw):
    seen["target"] = target.clone()
    return inner(xi, target, aux, **kw)

  s.gmmvi.update = spy
  xi, aux = s.sample(4)
  raw = torch.tensor([1.0, 2.0, 4.0, 8.0])  # budget 2 -> C~ = 0.5, 1, 2, 4
  info = s.update(xi, raw, aux)
  # target = |beta| * scale * min(C~, 1) = 6 * (0.5, 1, 1, 1)
  assert torch.allclose(seen["target"].cpu().float(), torch.tensor([3.0, 6.0, 6.0, 6.0]))
  assert info["sampler/cost_score_clipped_fraction"] == 0.5
  # The dual sees the unclipped mean C~ = 1.875: ema 0.5 * 1 + 0.5 * 1.875 = 1.4375.
  assert math.isclose(info["sampler/cost_value"], 1.875, rel_tol=1e-6)
  assert math.isclose(info["sampler/cost_budget_violation"], 0.4375, rel_tol=1e-6)
  with pytest.raises(ValueError):
    DualBetaGMMVI(dom, mode="reward", initial_beta=-1.0, budget=0.1, score_clip=1.0)

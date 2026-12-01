"""Constrained PPO variants as RSL-RL ``PPO`` subclasses (work order 7.2).

Selected through ``cfg["algorithm"]["class_name"]`` (e.g.
``"rsdr_mjwarp.safe.ppo:PPOLagrangian"``); RSL-RL's PPO, storage and runner are unchanged.
All variants read the per-step costs ``extras["cost"]`` [num_envs, K] written by the env's
cost event term (rsdr_mjwarp.safe.cost).

CostPPO        plain PPO that only records costs (unconstrained baseline with cost logging).
CaTPPO         Constraints as Terminations (Chane-Sane et al., 2024): a constraint violation
               becomes a termination probability delta = max_k p_max_k * clip(c_k / c_max_k,
               0, 1). As in the paper, episodes are not actually ended: the reward is scaled
               by (1 - delta) and the GAE continuation by (1 - delta), so violating states
               lose their future return. No extra resets (keeps resets synchronized, work
               order 7.2 caution). Hard-constraint flavour, no budget.
PPOLagrangian  PPO-Lagrangian with K constraints: a cost critic V_c(o_critic) with K outputs
               on the critic observations (which carry the privileged xi), cost GAE, and
               policy advantage (A_r - sum_k lambda_k A_c,k) / (1 + sum_k lambda_k). The
               reward advantage is standardized by PPO as usual; cost advantages are only
               centred, so lambda keeps a fixed meaning. lambda_k <- clip(lambda_k + lr (J_c,k
               - d_k), 0, lambda_max), where J_c,k is the mean undiscounted cost sum of the
               episodes that *finished* since the last lambda update (work order: no partial
               episodes; with synchronized resets all episodes finish together). Budgets d_k
               are in the cost's own units (violating steps per episode for indicators).

               gym-f1 PPO-Lag options (all off by default): cost_adv_normalization
               "standard" with cost_adv_std_floor (cost advantages standardized like the
               reward one, std floored), lagrangian_objective_normalization=False (A_r -
               sum_k lambda_k A_c,k, no 1 + sum lambda), lagrangian_cost_ema_decay (lambda
               steps on an EMA of J_c, initialised at the budget), lagrangian_min_episodes
               (finished episodes pooled until at least this many), cost_bootstrap_time_outs
               =False (the budget ends at the time limit: no cost bootstrap on time-outs).
               lagrangian_violation_clip bounds J_c - d per lambda step (gym-f1's cost is
               one 0/1 collision per episode, so there |J_c - d| <= 1; here costs count
               violating steps, up to ~100 for the untrained policy's table pressing).

               xi-wise multiplier (lagrangian_xi=True): one constraint per xi,
               J_c,k(pi; xi) <= d_k for every xi, with a multiplier function lambda_k(xi) =
               clip(h_k(xi), 0, lambda_max), h an MLP on xi scaled to [-1, 1]. Dual step
               in function space: for the finished episodes (xi_i, C_i) the targets
               clip(lambda(xi_i) + lr (C_i - d), 0, lambda_max) are regressed onto h
               (lagrangian_xi_fit_steps Adam steps, full batch), so lambda(xi) moves with
               the local mean cost E[C | xi] - d; with a constant h this is the scalar
               update above. Each transition uses the lambda of its own episode's xi.

               Constraint under the uniform xi distribution (cost_importance_weighting=
               True, needs the RSDR env wrapper): training xi come from the sampler q, so
               the plain J_c is E_q[C] and a sampler that favours costly xi tightens the
               budget. With w = U(xi) / q(xi) of each episode's xi (q = the sampler state
               that drew it), J_c is the self-normalized estimate sum w C / sum w of
               E_U[C], and the cost advantages are multiplied by w / mean(w) over the
               rollout (gradient of E_U[C] from q samples). w is truncated at cost_iw_clip
               (before both). The reward part stays under q (the RSDR objective).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.algorithms import PPO
from rsl_rl.utils import resolve_class

from rsdr_mjwarp.safe.cost import cost_names


def discounted_gae(
  rewards: torch.Tensor, values: torch.Tensor, last_values: torch.Tensor, continuation: torch.Tensor,
  gamma: float, lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
  """GAE over [T, N, K] with a per-step continuation factor in [0, 1] (0 = terminal).

  continuation[t] multiplies the bootstrap from step t to t+1 (1 - done, possibly times
  1 - delta for CaT). Returns (returns, advantages).
  """
  T = rewards.shape[0]
  adv = torch.zeros_like(last_values)
  returns = torch.zeros_like(rewards)
  for t in reversed(range(T)):
    next_values = last_values if t == T - 1 else values[t + 1]
    delta = rewards[t] + continuation[t] * gamma * next_values - values[t]
    adv = delta + continuation[t] * gamma * lam * adv
    returns[t] = adv + values[t]
  return returns, returns - values


class CostPPO(PPO):
  """PPO that records costs per transition and the cost sums of finished episodes."""

  def __init__(
    self, actor, critic, storage, *,
    cost_limits: tuple[float, ...] | list[float] = (),
    cost_gamma: float | None = None,
    cost_lam: float | None = None,
    lagrangian_lr: float = 0.01,
    lagrangian_init: float = 0.0,
    lagrangian_max: float = 100.0,
    cost_critic_lr: float = 1e-3,
    cost_adv_normalization: str = "center",
    cost_adv_std_floor: float = 0.0,
    lagrangian_objective_normalization: bool = True,
    lagrangian_cost_ema_decay: float = 0.0,
    lagrangian_min_episodes: int = 1,
    lagrangian_violation_clip: float | None = None,
    cost_bootstrap_time_outs: bool = True,
    lagrangian_xi: bool = False,
    lagrangian_xi_hidden: tuple[int, ...] | list[int] = (64, 64),
    lagrangian_xi_net_lr: float = 1e-3,
    lagrangian_xi_fit_steps: int = 200,
    cost_importance_weighting: bool = False,
    cost_iw_clip: float | None = 10.0,
    cat_p_max: tuple[float, ...] | list[float] = (),
    cat_cost_max: tuple[float, ...] | list[float] = (),
    **kwargs,
  ) -> None:
    super().__init__(actor, critic, storage, **kwargs)
    self.cost_limits_cfg = tuple(cost_limits)
    self.cost_gamma = self.gamma if cost_gamma is None else cost_gamma
    self.cost_lam = self.lam if cost_lam is None else cost_lam
    self.lagrangian_lr = lagrangian_lr
    self.lagrangian_init = lagrangian_init
    self.lagrangian_max = lagrangian_max
    self.cost_critic_lr = cost_critic_lr
    if cost_adv_normalization not in ("center", "standard", "none"):
      raise ValueError(f"cost_adv_normalization: {cost_adv_normalization!r}")
    self.cost_adv_normalization = cost_adv_normalization
    self.cost_adv_std_floor = cost_adv_std_floor
    self.lagrangian_objective_normalization = lagrangian_objective_normalization
    if not 0.0 <= lagrangian_cost_ema_decay < 1.0:
      raise ValueError("lagrangian_cost_ema_decay must be in [0, 1)")
    self.lagrangian_cost_ema_decay = lagrangian_cost_ema_decay
    self.lagrangian_min_episodes = max(1, int(lagrangian_min_episodes))
    self.lagrangian_violation_clip = lagrangian_violation_clip
    self.cost_bootstrap_time_outs = cost_bootstrap_time_outs
    self.lagrangian_xi = lagrangian_xi
    self.lagrangian_xi_hidden = tuple(lagrangian_xi_hidden)
    self.lagrangian_xi_net_lr = lagrangian_xi_net_lr
    self.lagrangian_xi_fit_steps = lagrangian_xi_fit_steps
    self.cost_importance_weighting = cost_importance_weighting
    self.cost_iw_clip = cost_iw_clip
    self.cat_p_max_cfg = tuple(cat_p_max)
    self.cat_cost_max_cfg = tuple(cat_cost_max)
    self.cost_names: tuple[str, ...] = ()

  # Construction: RSL-RL's OnPolicyRunner calls ``alg_class.construct_algorithm``.

  @staticmethod
  def construct_algorithm(obs, env, cfg: dict, device: str):
    alg = PPO.construct_algorithm(obs, env, cfg, device)
    alg.setup_costs(obs, env, cfg)
    return alg

  def setup_costs(self, obs, env, cfg: dict) -> None:
    self.cost_names = cost_names(env)
    k = len(self.cost_names)
    st = self.storage
    t, n = st.num_transitions_per_env, st.num_envs
    self.costs = torch.zeros(t, n, k, device=self.device)
    self.episode_cost = torch.zeros(n, k, device=self.device)
    self._finished_sum = torch.zeros(k, device=self.device)
    self._finished_count = 0
    self._finished_wsum = 0.0
    self._w_fn = None  # importance weight U/q per env (set by PPOLagrangian if needed)
    self._w_step: torch.Tensor | None = None
    self._finished_eps: list[tuple[torch.Tensor, torch.Tensor]] = []  # (xi, C) per finished episode
    self._xi_fn = None  # current xi per env scaled to [-1, 1] (set by PPOLagrangian if needed)
    self._xi_step: torch.Tensor | None = None
    self.last_episode_cost = torch.full((k,), float("nan"))

  def _expand(self, values: tuple[float, ...], default: float, what: str) -> torch.Tensor:
    k = len(self.cost_names)
    if len(values) == 0:
      values = (default,) * k
    elif len(values) == 1:
      values = values * k
    if len(values) != k:
      raise ValueError(f"{what}: {len(values)} values for {k} costs {self.cost_names}")
    return torch.tensor(values, dtype=torch.float32, device=self.device)

  # Rollout.

  def _record_costs(self, extras: dict, dones: torch.Tensor) -> torch.Tensor:
    if "cost" not in extras:
      raise KeyError("extras['cost'] missing: attach the cost event term (rsdr_mjwarp.safe.cost.attach_costs)")
    cost = extras["cost"].to(self.device)
    self.costs[self.storage.step] = cost
    self.episode_cost += cost
    done = dones.view(-1) > 0
    if bool(done.any()):
      if self._w_step is None:
        self._finished_sum += self.episode_cost[done].sum(0)
      else:  # weight of the episodes that just ended (read at act time)
        w = self._w_step[done]
        self._finished_sum += (w[:, None] * self.episode_cost[done]).sum(0)
        self._finished_wsum += float(w.sum())
      self._finished_count += int(done.sum())
      if self._xi_step is not None:  # xi of the episodes that just ended (read at act time)
        self._finished_eps.append((self._xi_step[done].clone(), self.episode_cost[done].clone()))
      self.episode_cost[done] = 0.0
    return cost

  def process_env_step(self, obs, rewards, dones, extras) -> None:
    self._record_costs(extras, dones)
    super().process_env_step(obs, rewards, dones, extras)

  def _take_finished(self) -> torch.Tensor | None:
    """Mean cost sums of the episodes finished since the last call (None if none, or fewer
    than lagrangian_min_episodes: those stay pooled for the next call)."""
    if self._finished_count == 0 or self._finished_count < self.lagrangian_min_episodes:
      return None
    norm = self._finished_count if self._w_step is None else self._finished_wsum
    mean = self._finished_sum / norm
    self._finished_sum.zero_()
    self._finished_count = 0
    self._finished_wsum = 0.0
    self.last_episode_cost = mean.cpu()
    return mean

  def update(self) -> dict[str, float]:
    finished = self._take_finished()
    losses = super().update()
    losses.update(self._cost_log(finished))
    return losses

  def _cost_log(self, finished: torch.Tensor | None) -> dict[str, float]:
    out = {}
    for k, name in enumerate(self.cost_names):
      out[f"cost_rate/{name}"] = float(self.costs[..., k].mean())
      if finished is not None:
        out[f"episode_cost/{name}"] = float(finished[k])
    return out


class CaTPPO(CostPPO):
  """Constraints as Terminations: soft termination probability from the costs."""

  def setup_costs(self, obs, env, cfg: dict) -> None:
    super().setup_costs(obs, env, cfg)
    self.cat_p_max = self._expand(self.cat_p_max_cfg, 0.25, "cat_p_max")
    self.cat_cost_max = self._expand(self.cat_cost_max_cfg, 1.0, "cat_cost_max")
    t, n = self.costs.shape[:2]
    self.cat_delta = torch.zeros(t, n, device=self.device)

  def process_env_step(self, obs, rewards, dones, extras) -> None:
    step = self.storage.step
    cost = self._record_costs(extras, dones)
    delta = (self.cat_p_max * torch.clamp(cost / self.cat_cost_max, 0.0, 1.0)).max(dim=-1).values
    self.cat_delta[step] = delta
    PPO.process_env_step(self, obs, rewards * (1.0 - delta), dones, extras)

  def compute_returns(self, obs) -> None:
    st = self.storage
    hidden = self.critic.get_hidden_state()
    last_values = self.critic(obs).detach()
    self.critic.reset(hidden_state=hidden)
    cont = (1.0 - st.dones.float()) * (1.0 - self.cat_delta.unsqueeze(-1))
    st.returns, st.advantages = discounted_gae(st.rewards, st.values, last_values, cont, self.gamma, self.lam)
    if not self.normalize_advantage_per_mini_batch and st.advantages.numel() > 1:
      st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)

  def update(self) -> dict[str, float]:
    losses = super().update()
    losses["cat_delta_mean"] = float(self.cat_delta.mean())
    return losses


class XiMultiplier(nn.Module):
  """lambda_k(xi) = clip(h_k(xi), 0, lambda_max) with h an MLP; starts constant at init."""

  def __init__(self, dim: int, k: int, hidden: tuple[int, ...], init: float, lambda_max: float) -> None:
    super().__init__()
    layers, d = [], dim
    for h in hidden:
      layers += [nn.Linear(d, h), nn.ELU()]
      d = h
    last = nn.Linear(d, k)
    nn.init.zeros_(last.weight)
    nn.init.constant_(last.bias, init)
    self.net = nn.Sequential(*layers, last)
    self.lambda_max = lambda_max

  def raw(self, xi: torch.Tensor) -> torch.Tensor:
    return self.net(xi)

  def forward(self, xi: torch.Tensor) -> torch.Tensor:
    return self.net(xi).clamp(0.0, self.lambda_max)


class PPOLagrangian(CostPPO):
  """PPO-Lagrangian with a K-output cost critic on the (privileged) critic observations."""

  def setup_costs(self, obs, env, cfg: dict) -> None:
    super().setup_costs(obs, env, cfg)
    k = len(self.cost_names)
    if len(self.cost_limits_cfg) == 0:
      raise ValueError("PPOLagrangian needs cost_limits (one budget per cost or one for all)")
    self.cost_limits = self._expand(self.cost_limits_cfg, 0.0, "cost_limits")
    critic_class, critic_cfg = resolve_class(cfg["critic"])
    self.cost_critic = critic_class(obs, cfg["obs_groups"], "critic", k, **critic_cfg).to(self.device)
    print(f"Cost critic ({k} costs {self.cost_names}): {self.cost_critic}")
    self.cost_optimizer = torch.optim.Adam(self.cost_critic.parameters(), lr=self.cost_critic_lr)
    t, n = self.costs.shape[:2]
    self.cost_values = torch.zeros(t, n, k, device=self.device)
    self.cost_returns = torch.zeros(t, n, k, device=self.device)
    self.lagrange = torch.full((k,), float(self.lagrangian_init), device=self.device)
    self.cost_ema = self.cost_limits.clone()  # gym-f1: the EMA starts at the budget
    self.xi_multiplier = None
    if self.lagrangian_xi:
      state = getattr(env, "state", None)  # RsdrVecEnv's RsdrEnvState: active xi per env
      if state is None or not hasattr(state, "active_xi"):
        raise ValueError("lagrangian_xi needs the RSDR env wrapper (per-env xi)")
      low, high, _ = state.adapter.domain.tensors(self.device)
      self._xi_fn = lambda: 2.0 * (state.active_xi.to(self.device) - low) / (high - low) - 1.0
      dim = low.numel()
      self.xi_multiplier = XiMultiplier(
        dim, k, self.lagrangian_xi_hidden, float(self.lagrangian_init), float(self.lagrangian_max)
      ).to(self.device)
      self.xi_optimizer = torch.optim.Adam(self.xi_multiplier.parameters(), lr=self.lagrangian_xi_net_lr)
      self.xi_rollout = torch.zeros(t, n, dim, device=self.device)
    self.w_rollout = None
    if self.cost_importance_weighting:
      if not hasattr(env, "log_importance_weight"):
        raise ValueError("cost_importance_weighting needs the RSDR env wrapper (RsdrVecEnv)")
      clip = self.cost_iw_clip

      def w_fn() -> torch.Tensor:
        w = env.log_importance_weight().to(self.device).exp()
        return w if clip is None else w.clamp(max=clip)

      self._w_fn = w_fn
      self.w_rollout = torch.ones(t, n, device=self.device)

  def act(self, obs):
    step = self.storage.step
    actions = super().act(obs)
    self.cost_values[step] = self.cost_critic(obs).detach()
    if self._xi_fn is not None:
      self._xi_step = self._xi_fn()
      self.xi_rollout[step] = self._xi_step
    if self._w_fn is not None:
      self._w_step = self._w_fn()
      self.w_rollout[step] = self._w_step
    return actions

  def process_env_step(self, obs, rewards, dones, extras) -> None:
    step = self.storage.step
    super().process_env_step(obs, rewards, dones, extras)
    if self.cost_bootstrap_time_outs and "time_outs" in extras:  # bootstrap like PPO's rewards
      t_out = extras["time_outs"].to(self.device).float().view(-1, 1)
      self.costs[step] += self.cost_gamma * self.cost_values[step] * t_out

  def _violation(self, cost: torch.Tensor) -> torch.Tensor:
    v = cost - self.cost_limits
    c = self.lagrangian_violation_clip
    return v if c is None else v.clamp(-c, c)

  def _lambda_per_sample(self) -> torch.Tensor:
    """lambda for every transition: [K] (scalar multiplier) or [T, N, K] (xi-wise)."""
    if self.xi_multiplier is None:
      return self.lagrange
    with torch.no_grad():
      return self.xi_multiplier(self.xi_rollout)

  def compute_returns(self, obs) -> None:
    super().compute_returns(obs)  # reward returns and standardized reward advantages
    st = self.storage
    last_cost_values = self.cost_critic(obs).detach()
    cont = (1.0 - st.dones.float()).expand_as(self.costs)
    self.cost_returns, cost_adv = discounted_gae(
      self.costs, self.cost_values, last_cost_values, cont, self.cost_gamma, self.cost_lam
    )
    if self.cost_adv_normalization != "none":
      cost_adv = cost_adv - cost_adv.mean(dim=(0, 1), keepdim=True)
    if self.cost_adv_normalization == "standard":
      cost_adv = cost_adv / (cost_adv.std(dim=(0, 1), keepdim=True).clamp(min=self.cost_adv_std_floor) + 1e-8)
    if self.w_rollout is not None:
      cost_adv = cost_adv * (self.w_rollout / self.w_rollout.mean()).unsqueeze(-1)
    lam = self._lambda_per_sample()
    adv = st.advantages - (cost_adv * lam).sum(-1, keepdim=True)
    if self.lagrangian_objective_normalization:
      adv = adv / (1.0 + lam.sum(-1, keepdim=True))
    st.advantages = adv

  def _update_cost_critic(self) -> float:
    st = self.storage
    obs = st.observations.flatten(0, 1)
    targets = self.cost_returns.flatten(0, 1)
    old = self.cost_values.flatten(0, 1)
    n = targets.shape[0]
    mb = n // self.num_mini_batches
    total = 0.0
    for _ in range(self.num_learning_epochs):
      perm = torch.randperm(n, device=self.device)
      for i in range(self.num_mini_batches):
        idx = perm[i * mb : (i + 1) * mb]
        pred = self.cost_critic(obs[idx])
        if self.use_clipped_value_loss:
          clipped = old[idx] + (pred - old[idx]).clamp(-self.clip_param, self.clip_param)
          loss = torch.max((pred - targets[idx]).pow(2), (clipped - targets[idx]).pow(2)).mean()
        else:
          loss = (pred - targets[idx]).pow(2).mean()
        self.cost_optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.cost_critic.parameters(), self.max_grad_norm)
        self.cost_optimizer.step()
        total += loss.item()
    self.cost_critic.update_normalization(obs)
    return total / (self.num_learning_epochs * self.num_mini_batches)

  def _update_xi_multiplier(self) -> dict[str, float]:
    """Functional dual step on the pooled finished episodes (xi_i, C_i)."""
    xi = torch.cat([x for x, _ in self._finished_eps])
    c = torch.cat([y for _, y in self._finished_eps])
    self._finished_eps.clear()
    net = self.xi_multiplier
    with torch.no_grad():
      target = (net(xi) + self.lagrangian_lr * self._violation(c)).clamp(0.0, net.lambda_max)
    for _ in range(self.lagrangian_xi_fit_steps):
      loss = (net.raw(xi) - target).pow(2).mean()
      self.xi_optimizer.zero_grad()
      loss.backward()
      self.xi_optimizer.step()
    with torch.no_grad():
      lam = net(xi)
    self.lagrange = lam.mean(0)  # batch mean (logging; the "lagrangian" sampler score)
    out = {"lambda_xi_fit_mse": float(loss), "lambda_xi_episodes": float(len(xi))}
    for k, name in enumerate(self.cost_names):
      out[f"lambda_xi_max/{name}"] = float(lam[:, k].max())
      out[f"lambda_xi_above_0.1/{name}"] = float((lam[:, k] > 0.1).float().mean())
    return out

  def update(self) -> dict[str, float]:
    cost_value_loss = self._update_cost_critic()
    finished = self._take_finished()
    losses = PPO.update(self)  # clears the storage
    if finished is not None:  # lambda from finished episodes only
      if self.xi_multiplier is not None:
        losses.update(self._update_xi_multiplier())
      else:
        d = self.lagrangian_cost_ema_decay
        self.cost_ema = d * self.cost_ema + (1.0 - d) * finished
        self.lagrange = torch.clamp(
          self.lagrange + self.lagrangian_lr * self._violation(self.cost_ema), 0.0, self.lagrangian_max
        )
    losses["cost_value"] = cost_value_loss
    if self.w_rollout is not None:
      w = self.w_rollout
      losses["cost_iw/ess_fraction"] = float(w.sum() ** 2 / (w.pow(2).sum() * w.numel()))
      losses["cost_iw/max"] = float(w.max())
      if self.cost_iw_clip is not None:
        losses["cost_iw/clipped_fraction"] = float((w >= self.cost_iw_clip).float().mean())
    for k, name in enumerate(self.cost_names):
      losses[f"lambda/{name}"] = float(self.lagrange[k])
      if self.lagrangian_cost_ema_decay > 0 and self.xi_multiplier is None:
        losses[f"cost_ema/{name}"] = float(self.cost_ema[k])
    losses.update(self._cost_log(finished))
    return losses

  def train_mode(self) -> None:
    super().train_mode()
    if hasattr(self, "cost_critic"):
      self.cost_critic.train()

  def eval_mode(self) -> None:
    super().eval_mode()
    if hasattr(self, "cost_critic"):
      self.cost_critic.eval()

  def save(self) -> dict:
    d = super().save()
    d["cost_critic_state_dict"] = self.cost_critic.state_dict()
    d["cost_optimizer_state_dict"] = self.cost_optimizer.state_dict()
    d["lagrange"] = self.lagrange.cpu()
    d["cost_ema"] = self.cost_ema.cpu()
    if self.xi_multiplier is not None:
      d["xi_multiplier_state_dict"] = self.xi_multiplier.state_dict()
      d["xi_optimizer_state_dict"] = self.xi_optimizer.state_dict()
    return d

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    out = super().load(loaded_dict, load_cfg, strict)
    if "cost_critic_state_dict" in loaded_dict and (load_cfg is None or load_cfg.get("critic")):
      self.cost_critic.load_state_dict(loaded_dict["cost_critic_state_dict"], strict=strict)
      if load_cfg is None or load_cfg.get("optimizer"):
        self.cost_optimizer.load_state_dict(loaded_dict["cost_optimizer_state_dict"])
      self.lagrange = loaded_dict["lagrange"].to(self.device)
      if "cost_ema" in loaded_dict:
        self.cost_ema = loaded_dict["cost_ema"].to(self.device)
      if self.xi_multiplier is not None and "xi_multiplier_state_dict" in loaded_dict:
        self.xi_multiplier.load_state_dict(loaded_dict["xi_multiplier_state_dict"])
        self.xi_optimizer.load_state_dict(loaded_dict["xi_optimizer_state_dict"])
    return out

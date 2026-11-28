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
      self._finished_sum += self.episode_cost[done].sum(0)
      self._finished_count += int(done.sum())
      self.episode_cost[done] = 0.0
    return cost

  def process_env_step(self, obs, rewards, dones, extras) -> None:
    self._record_costs(extras, dones)
    super().process_env_step(obs, rewards, dones, extras)

  def _take_finished(self) -> torch.Tensor | None:
    """Mean cost sums of the episodes finished since the last call (None if none)."""
    if self._finished_count == 0:
      return None
    mean = self._finished_sum / self._finished_count
    self._finished_sum.zero_()
    self._finished_count = 0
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

  def act(self, obs):
    actions = super().act(obs)
    self.cost_values[self.storage.step] = self.cost_critic(obs).detach()
    return actions

  def process_env_step(self, obs, rewards, dones, extras) -> None:
    step = self.storage.step
    super().process_env_step(obs, rewards, dones, extras)
    if "time_outs" in extras:  # bootstrap costs on time-outs like PPO does for rewards
      t_out = extras["time_outs"].to(self.device).float().view(-1, 1)
      self.costs[step] += self.cost_gamma * self.cost_values[step] * t_out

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
      cost_adv = cost_adv / (cost_adv.std(dim=(0, 1), keepdim=True) + 1e-8)
    lam = self.lagrange
    st.advantages = (st.advantages - (cost_adv * lam).sum(-1, keepdim=True)) / (1.0 + lam.sum())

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

  def update(self) -> dict[str, float]:
    cost_value_loss = self._update_cost_critic()
    finished = self._take_finished()
    losses = PPO.update(self)  # clears the storage
    if finished is not None:  # lambda from finished episodes only
      self.lagrange = torch.clamp(
        self.lagrange + self.lagrangian_lr * (finished - self.cost_limits), 0.0, self.lagrangian_max
      )
    losses["cost_value"] = cost_value_loss
    for k, name in enumerate(self.cost_names):
      losses[f"lambda/{name}"] = float(self.lagrange[k])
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
    return d

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    out = super().load(loaded_dict, load_cfg, strict)
    if "cost_critic_state_dict" in loaded_dict and (load_cfg is None or load_cfg.get("critic")):
      self.cost_critic.load_state_dict(loaded_dict["cost_critic_state_dict"], strict=strict)
      if load_cfg is None or load_cfg.get("optimizer"):
        self.cost_optimizer.load_state_dict(loaded_dict["cost_optimizer_state_dict"])
      self.lagrange = loaded_dict["lagrange"].to(self.device)
    return out

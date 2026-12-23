"""LEAP trial context. No dynamics, rewards or object state enter the policy."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

PUBLIC = 48


class HistoryStudent(nn.Module):
    def __init__(self, length=16):
        super().__init__()
        self.length = length
        self.register_buffer("mean", torch.zeros(1, PUBLIC))
        self.register_buffer("scale", torch.ones(1, PUBLIC))
        self.embed = nn.Linear(PUBLIC, 64)
        self.position = nn.Parameter(torch.randn(1, length, 64) * 0.02)
        self.block = nn.TransformerEncoderLayer(
            64, 4, 128, dropout=0.0, batch_first=True
        )

    @torch.no_grad()
    def initialize(self, teacher):
        norm = teacher.obs_normalizer
        self.mean.copy_(norm.mean[:PUBLIC])
        self.scale.copy_(norm.std[:PUBLIC] + norm.eps)

    def append(self, history, public, done):
        if public.shape[-1] != PUBLIC:
            raise ValueError(
                "Expected only joint position, previous command and joint velocity"
            )
        x = (public - self.mean) / self.scale
        if history is None:
            return x[:, None].expand(-1, self.length, -1)
        prev = torch.where(done[:, None, None].bool(), x[:, None], history[:, 1:])
        return torch.cat((prev, x[:, None]), 1)

    def features(self, history):
        return self.block(self.embed(history) + self.position)[:, -1]


class FlowActionStudent(HistoryStudent):
    """Conditional flow matching from a standard normal to applied joint commands."""

    def __init__(self, length=16, solver_steps=8, chunk=1):
        super().__init__(length)
        self.solver_steps = solver_steps
        self.chunk = chunk
        self.velocity = nn.Sequential(
            nn.Linear(64 + PUBLIC + 16 * chunk + 1, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 16 * chunk),
        )

    def condition(self, history):
        return torch.cat((history[:, -1], self.features(history)), -1)

    def flow_loss(self, condition, target, generator, valid=None):
        noise = torch.randn(target.shape, device=target.device, generator=generator)
        time = torch.rand((len(target), 1), device=target.device, generator=generator)
        xt = torch.lerp(noise, target, time)
        pred = self.velocity(torch.cat((condition, xt, time), -1))
        error = (pred - (target - noise)).square()
        if valid is None:
            return error.mean()
        return (
            error.view(len(target), self.chunk, 16).mean(-1) * valid
        ).sum() / valid.sum()

    @torch.no_grad()
    def sample(self, condition, generator, noise=None):
        x = noise
        if x is None:
            x = torch.randn(
                (len(condition), 16 * self.chunk),
                device=condition.device,
                generator=generator,
            )
        for i in range(self.solver_steps):
            t = x.new_full((len(x), 1), i / self.solver_steps)
            x = x + self.velocity(torch.cat((condition, x, t), -1)) / self.solver_steps
        # LEAP's action manager applies tanh exactly once to these raw commands.
        return torch.atanh(x.clamp(-0.999999, 0.999999))


# Local/flat context, episodes per physical draw, hierarchical memory.
CONFIG = {
    "s9": (128, 1, False),
    "s10": (256, 1, False),
    "s11": (512, 1, False),
    "s12": (1024, 2, False),
    "s13": (2048, 4, False),
    "s14": (512, 4, True),
}


class Memory(NamedTuple):
    frames: torch.Tensor
    episode: torch.Tensor
    summaries: torch.Tensor
    last: torch.Tensor


class TrialStudent(FlowActionStudent):
    def __init__(self, method):
        length, self.episodes, self.hierarchical = CONFIG[method]
        super().__init__(length)
        if self.episodes > 1:
            self.embed = nn.Linear(PUBLIC + 2, 64)
        if self.hierarchical:
            self.high = nn.TransformerEncoderLayer(
                64, 4, 128, dropout=0.0, batch_first=True
            )
            self.slot = nn.Parameter(torch.randn(1, self.episodes, 64) * 0.02)

    @torch.no_grad()
    def append_trial(self, state, public, done):
        x = (public - self.mean) / self.scale
        n = len(x)
        if state is None:
            episode = torch.zeros(n, device=x.device, dtype=torch.long)
            done = torch.ones_like(episode, dtype=torch.bool)
            summaries = x.new_zeros(n, self.episodes - 1, 64)
        else:
            done = done.bool()
            episode = (state.episode + done.long()) % self.episodes
            summaries = state.summaries
            if self.hierarchical:
                updated = torch.cat((summaries[:, 1:], state.last[:, None]), 1)
                summaries = torch.where(done[:, None, None], updated, summaries)
                summaries = torch.where((episode == 0)[:, None, None], 0.0, summaries)
        if self.episodes > 1:
            x = torch.cat(
                (
                    x,
                    done[:, None].float(),
                    episode[:, None].float() / (self.episodes - 1),
                ),
                1,
            )
        if state is None:
            frames = x[:, None].expand(-1, self.length, -1)
        else:
            reset = done if self.hierarchical else done & (episode == 0)
            frames = state.frames.roll(-1, 1)
            frames[:, -1] = x
            # Replace expired trials with first-frame padding, as in S4.
            ids = reset.nonzero().flatten()
            frames[ids] = x[ids, None]
        return Memory(frames, episode, summaries, x.new_zeros(n, 64))

    def features(self, frames):
        """Exact last output of the one-layer encoder, without a T x T attention matrix.

        Move the linear K projection onto the query and the V projection after pooling.
        Bias of K cancels in softmax. History is raw, detached; all weights retain gradients.
        """
        b = self.block
        att = b.self_attn
        q, k, v = att.in_proj_weight.chunk(3)
        qb, _, vb = att.in_proj_bias.chunk(3)
        current = self.embed(frames[:, -1]) + self.position[0, -1]
        query = F.linear(current, q, qb).view(-1, 4, 16)
        query = torch.einsum("nhd,hde->nhe", query, k.view(4, 16, 64))
        raw_q = query @ self.embed.weight
        scores = torch.bmm(raw_q, frames.transpose(1, 2)) + query @ self.position[0].T
        weights = (scores * 0.25).softmax(-1)
        pooled = self.embed(torch.bmm(weights, frames)) + weights @ self.position[0]
        out = torch.einsum("nhe,hde->nhd", pooled, v.view(4, 16, 64)).flatten(1) + vb
        z = b.norm1(current + att.out_proj(out))
        return b.norm2(z + b.linear2(b.activation(b.linear1(z))))

    def trial_condition(self, state):
        z = self.features(state.frames)
        state = state._replace(last=z.detach())
        if self.hierarchical:
            tokens = torch.cat((state.summaries, z[:, None]), 1) + self.slot
            mask = torch.arange(self.episodes, device=z.device)[None, :] < (
                self.episodes - 1 - state.episode[:, None]
            )
            z = self.high(tokens, src_key_padding_mask=mask)[:, -1]
        return torch.cat((state.frames[:, -1, :PUBLIC], z), -1), state

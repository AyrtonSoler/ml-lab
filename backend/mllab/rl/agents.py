"""Reinforcement learning algorithms over mllab.rl.envs: DQN (double, with target network), PPO (clipped, GAE) and
neuroevolution (a genetic algorithm over the weights). Small MLPs, CPU: the environments are the bottleneck."""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np

Policy = Callable[[np.ndarray], tuple[int, list[float], list[list[float]], float | None]]
"""obs -> (action, outputs shown in the replay (Q-values or probabilities), hidden activations, value or None)"""


def mlp(n_in: int, hidden: list[int], n_out: int, act: str):
    from torch import nn

    layers, d = [], n_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.Tanh() if act == "tanh" else nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


def forward_acts(net, x):
    """Forward pass that also returns each hidden layer's activations."""
    from torch import nn

    acts = []
    for m in net:
        x = m(x)
        if isinstance(m, nn.Tanh | nn.ReLU):
            acts.append(x)
    return x, acts


def _round(v, n: int = 32) -> list[float]:
    return [round(float(a), 3) for a in v[:n]]


def play(env, policy: Policy, max_frames: int = 400) -> dict:
    """One episode with the greedy policy, recorded frame by frame for the browser replay."""
    obs = env.reset()
    frames, total = [], 0.0
    for _ in range(max_frames):
        a, out, acts, value = policy(obs)
        f = {"s": env.frame(), "a": a, "out": [round(float(o), 4) for o in out], "acts": acts,
             "obs": _round(obs, 16)}
        if value is not None:
            f["v"] = round(float(value), 4)
        obs, r, done = env.step(a)
        total += r
        f["r"] = r
        frames.append(f)
        if done:
            break
    return {"frames": frames, "total": round(total, 3), "length": len(frames), "truncated": len(frames) >= max_frames}


class Smoother:
    def __init__(self):
        self.returns: list[float] = []
        self.best = -math.inf

    def add(self, r: float) -> None:
        self.returns.append(r)
        self.best = max(self.best, r)

    def pop(self) -> dict:
        if not self.returns:
            return {}
        out = {"episode_return": float(np.mean(self.returns)), "episodes": float(len(self.returns))}
        self.returns = []
        return out


# ================================================================================================== DQN
class DQN:
    def __init__(self, env_cls, cfg, seed: int):
        import torch

        self.torch, self.cfg = torch, cfg
        torch.manual_seed(seed)
        self.env = env_cls(seed)
        self.q = mlp(env_cls.OBS, cfg.hidden, len(env_cls.ACTIONS), cfg.activation)
        self.target = mlp(env_cls.OBS, cfg.hidden, len(env_cls.ACTIONS), cfg.activation)
        self.target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        n = cfg.buffer
        self.buf = {"o": np.zeros((n, env_cls.OBS), np.float32), "a": np.zeros(n, np.int64),
                    "r": np.zeros(n, np.float32), "o2": np.zeros((n, env_cls.OBS), np.float32),
                    "d": np.zeros(n, np.float32)}
        self.ptr = self.size = 0
        self.rng = np.random.default_rng(seed)
        self.n_actions = len(env_cls.ACTIONS)

    def epsilon(self, step: int) -> float:
        c = self.cfg
        return max(c.eps_end, 1.0 - (1.0 - c.eps_end) * step / max(1, c.eps_decay))

    def policy(self, obs: np.ndarray):
        t = self.torch
        with t.no_grad():
            q, acts = forward_acts(self.q, t.from_numpy(obs)[None])
        return int(q[0].argmax()), q[0].tolist(), [_round(h[0]) for h in acts], float(q[0].max())

    def train(self, tel, steps: int, on_tick) -> None:
        t, c = self.torch, self.cfg
        obs = self.env.reset()
        ep_r, sm, losses, qs = 0.0, Smoother(), [], []
        for step in range(1, steps + 1):
            if self.rng.random() < self.epsilon(step):
                a = int(self.rng.integers(self.n_actions))
            else:
                with t.no_grad():
                    a = int(self.q(t.from_numpy(obs)[None])[0].argmax())
            o2, r, done = self.env.step(a)
            i = self.ptr
            for k, v in (("o", obs), ("a", a), ("r", r), ("o2", o2), ("d", done)):
                self.buf[k][i] = v
            self.ptr, self.size = (i + 1) % c.buffer, min(self.size + 1, c.buffer)
            obs, ep_r = o2, ep_r + r
            if done:
                sm.add(ep_r)
                obs, ep_r = self.env.reset(), 0.0
            if self.size >= c.warmup:
                idx = self.rng.integers(self.size, size=c.batch_size)
                b = {k: t.from_numpy(v[idx]) for k, v in self.buf.items()}
                qa = self.q(b["o"]).gather(1, b["a"][:, None])[:, 0]
                with t.no_grad():
                    a2 = self.q(b["o2"]).argmax(1, keepdim=True)  # double DQN: online net picks, target evaluates
                    y = b["r"] + c.gamma * (1 - b["d"]) * self.target(b["o2"]).gather(1, a2)[:, 0]
                loss = t.nn.functional.smooth_l1_loss(qa, y)
                self.opt.zero_grad()
                loss.backward()
                t.nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
                self.opt.step()
                losses.append(float(loss.detach()))
                qs.append(float(qa.detach().mean()))
            if step % c.target_every == 0:
                self.target.load_state_dict(self.q.state_dict())
            if step % 500 == 0:
                tel.poll()
                if "lr" in tel.params:
                    for g in self.opt.param_groups:
                        g["lr"] = float(tel.params["lr"])
                vals = {**sm.pop(), "epsilon": self.epsilon(step)}
                if losses:
                    vals.update(loss=float(np.mean(losses)), q_mean=float(np.mean(qs)))
                    losses, qs = [], []
                tel.metric(step, **vals)
                on_tick(step)

    def state(self):
        return self.q.state_dict()

    def load_state(self, state) -> None:
        self.q.load_state_dict(state)


# ================================================================================================== PPO
class PPO:
    def __init__(self, env_cls, cfg, seed: int):
        import torch

        self.torch, self.cfg = torch, cfg
        torch.manual_seed(seed)
        self.envs = [env_cls(seed + i) for i in range(cfg.n_envs)]
        self.actor = mlp(env_cls.OBS, cfg.hidden, len(env_cls.ACTIONS), cfg.activation)
        self.critic = mlp(env_cls.OBS, cfg.hidden, 1, cfg.activation)
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)  # start close to a uniform policy
        self.opt = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()], lr=cfg.lr)
        self.gen = torch.Generator().manual_seed(seed)

    def policy(self, obs: np.ndarray):
        t = self.torch
        with t.no_grad():
            x = t.from_numpy(obs)[None]
            logits, acts = forward_acts(self.actor, x)
            p = t.softmax(logits[0], -1)
            v = self.critic(x)[0, 0]
        return int(p.argmax()), p.tolist(), [_round(h[0]) for h in acts], float(v)

    def train(self, tel, steps: int, on_tick) -> None:
        t, c = self.torch, self.cfg
        n, T = c.n_envs, c.rollout
        obs = np.stack([e.reset() for e in self.envs])
        ep_r = np.zeros(n)
        sm = Smoother()
        step, update = 0, 0
        while step < steps:
            Ob = np.zeros((T, n, obs.shape[1]), np.float32)
            A, R, D, LP, V = (np.zeros((T, n), np.float32) for _ in range(5))
            for k in range(T):
                with t.no_grad():
                    x = t.from_numpy(obs)
                    dist = t.distributions.Categorical(logits=self.actor(x))
                    a = dist.sample()
                    LP[k], V[k] = dist.log_prob(a).numpy(), self.critic(x)[:, 0].numpy()
                Ob[k], A[k] = obs, a.numpy()
                for j, e in enumerate(self.envs):
                    o2, r, done = e.step(int(a[j]))
                    R[k, j], D[k, j] = r, done
                    ep_r[j] += r
                    if done:
                        sm.add(ep_r[j])
                        ep_r[j] = 0
                        o2 = e.reset()
                    obs[j] = o2
            step += T * n
            with t.no_grad():
                last_v = self.critic(t.from_numpy(obs))[:, 0].numpy()
            adv = np.zeros_like(R)
            gae = np.zeros(n, np.float32)
            for k in reversed(range(T)):
                nv = last_v if k == T - 1 else V[k + 1]
                delta = R[k] + c.gamma * nv * (1 - D[k]) - V[k]
                gae = delta + c.gamma * c.gae_lambda * (1 - D[k]) * gae
                adv[k] = gae
            ret = adv + V
            bo, ba, blp = (t.from_numpy(z.reshape(T * n, *z.shape[2:])) for z in (Ob, A, LP))
            badv, bret = t.from_numpy(adv.reshape(-1)), t.from_numpy(ret.reshape(-1))
            badv = (badv - badv.mean()) / (badv.std() + 1e-8)
            stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": []}
            for _ in range(c.epochs):
                perm = t.randperm(T * n, generator=self.gen)
                for s in range(0, T * n, c.batch_size):
                    i = perm[s: s + c.batch_size]
                    dist = t.distributions.Categorical(logits=self.actor(bo[i]))
                    lp = dist.log_prob(ba[i].long())
                    ratio = (lp - blp[i]).exp()
                    pl = -t.min(ratio * badv[i], ratio.clamp(1 - c.clip, 1 + c.clip) * badv[i]).mean()
                    vl = ((self.critic(bo[i])[:, 0] - bret[i]) ** 2).mean()
                    ent = dist.entropy().mean()
                    loss = pl + 0.5 * vl - c.entropy * ent
                    self.opt.zero_grad()
                    loss.backward()
                    t.nn.utils.clip_grad_norm_([*self.actor.parameters(), *self.critic.parameters()], 0.5)
                    self.opt.step()
                    for k, v in (("policy_loss", pl), ("value_loss", vl), ("entropy", ent),
                                 ("approx_kl", (blp[i] - lp).mean())):
                        stats[k].append(float(v.detach()))
            update += 1
            tel.poll()
            if "lr" in tel.params:
                for g in self.opt.param_groups:
                    g["lr"] = float(tel.params["lr"])
            tel.metric(step, **sm.pop(), **{k: float(np.mean(v)) for k, v in stats.items()})
            on_tick(step)

    def state(self):
        return {**{f"actor.{k}": v for k, v in self.actor.state_dict().items()},
                **{f"critic.{k}": v for k, v in self.critic.state_dict().items()}}

    def load_state(self, state) -> None:
        self.actor.load_state_dict({k[6:]: v for k, v in state.items() if k.startswith("actor.")})
        self.critic.load_state_dict({k[7:]: v for k, v in state.items() if k.startswith("critic.")})


# ================================================================================================== neuroevolution
class Neuro:
    """Genetic algorithm: evaluate a population of networks, keep the best (elites), fill the rest with
    mutated copies of parents chosen by tournament. No gradients at all."""

    def __init__(self, env_cls, cfg, seed: int):
        self.env_cls, self.cfg = env_cls, cfg
        self.rng = np.random.default_rng(seed)
        self.sizes = [env_cls.OBS, *cfg.hidden, len(env_cls.ACTIONS)]
        self.n_params = sum(a * b + b for a, b in zip(self.sizes, self.sizes[1:], strict=False))
        scale = 1.0 / math.sqrt(max(self.sizes))
        self.pop = self.rng.normal(0, scale, (cfg.population, self.n_params)).astype(np.float32)
        self.best_w = self.pop[0].copy()
        self.envs = [env_cls(seed + 1000 + i) for i in range(cfg.episodes)]
        self.history: list[list[float]] = []

    def _layers(self, w):
        out, i = [], 0
        for a, b in zip(self.sizes, self.sizes[1:], strict=False):
            out.append((w[i: i + a * b].reshape(a, b), w[i + a * b: i + a * b + b]))
            i += a * b + b
        return out

    def _forward(self, w, x):
        acts = []
        layers = self._layers(w)
        for k, (W, b) in enumerate(layers):
            x = x @ W + b
            if k < len(layers) - 1:
                x = np.tanh(x) if self.cfg.activation == "tanh" else np.maximum(x, 0)
                acts.append(x)
        return x, acts

    def fitness(self, w) -> float:
        tot = 0.0
        for e in self.envs:
            o, done, steps = e.reset(), False, 0
            while not done and steps < 1000:
                o, r, done = e.step(int(self._forward(w, o)[0].argmax()))
                tot += r
                steps += 1
        return tot / len(self.envs)

    def policy(self, obs: np.ndarray):
        out, acts = self._forward(self.best_w, obs)
        return int(out.argmax()), out.tolist(), [_round(h) for h in acts], None

    def train(self, tel, steps: int, on_tick) -> None:
        c = self.cfg
        for gen in range(1, c.generations + 1):
            t0 = time.monotonic()
            fit = np.array([self.fitness(w) for w in self.pop])
            order = np.argsort(-fit)
            self.best_w = self.pop[order[0]].copy()
            self.history.append(sorted((round(float(f), 2) for f in fit), reverse=True))
            tel.metric(gen, best=float(fit[order[0]]), mean=float(fit.mean()), worst=float(fit.min()),
                       gen_seconds=time.monotonic() - t0)
            tel.send("population", {"generation": gen, "fitness": self.history[-1], "elites": c.elites,
                                    "history": [[h[0], float(np.mean(h)), h[-1]] for h in self.history]})
            tel.poll()
            sigma = float(tel.params.get("sigma", c.sigma))
            new = [self.pop[i].copy() for i in order[: c.elites]]
            while len(new) < c.population:
                cand = self.rng.integers(c.population, size=3)  # tournament of 3
                parent = self.pop[cand[np.argmax(fit[cand])]]
                new.append(parent + self.rng.normal(0, sigma, self.n_params).astype(np.float32))
            self.pop = np.stack(new)
            on_tick(gen)

    def state(self):
        import torch

        return {"weights": torch.from_numpy(self.best_w.copy())}

    def load_state(self, state) -> None:
        self.best_w = state["weights"].numpy().astype(np.float32)


ALGOS = {"dqn": DQN, "ppo": PPO, "neuro": Neuro}

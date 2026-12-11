"""Reinforcement learning job: an agent learns to play one of the lab's environments. Runs on the CPU with few
threads (small networks; the environment is the bottleneck) so it never competes with the GPU.

Live: metrics (return per episode, losses, epsilon...), "episode" = a replay of the current greedy policy with
what the network outputs and its hidden activations at every frame, and "population" for neuroevolution."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, Field

from ..rl import agents, envs
from ..telemetry import StopJob, Telemetry

INPUT = "none"


class Config(BaseModel):
    model_config = {"extra": "forbid"}

    env: Literal["pendulo", "serpiente", "atrapa"] = Field("pendulo", description="Juego")
    algo: Literal["dqn", "ppo", "neuro"] = Field("dqn", description="Algoritmo")
    hidden: list[Annotated[int, Field(ge=2, le=256)]] = Field(default_factory=lambda: [64, 64], min_length=1,
                                                              max_length=4, description="Capas ocultas")
    activation: Literal["tanh", "relu"] = Field("relu", description="Activación")
    steps: int = Field(60_000, ge=1000, le=3_000_000, description="Pasos de entrenamiento (DQN / PPO)")
    lr: float = Field(1e-3, gt=0, le=0.1, description="Learning rate")
    gamma: float = Field(0.99, ge=0.5, le=0.9999, description="Descuento γ: cuánto importa el futuro")
    # DQN
    buffer: int = Field(50_000, ge=1000, le=1_000_000, description="Memoria de repetición (DQN)")
    batch_size: int = Field(64, ge=8, le=4096, description="Tamaño de lote")
    warmup: int = Field(1000, ge=0, le=100_000, description="Pasos al azar antes de aprender (DQN)")
    eps_end: float = Field(0.05, ge=0, le=1, description="ε final: exploración mínima (DQN)")
    eps_decay: int = Field(20_000, ge=1, le=2_000_000, description="Pasos hasta llegar a ε final (DQN)")
    target_every: int = Field(500, ge=1, le=100_000, description="Copiar a la red objetivo cada (DQN)")
    # PPO
    n_envs: int = Field(8, ge=1, le=64, description="Partidas en paralelo (PPO)")
    rollout: int = Field(128, ge=8, le=4096, description="Pasos por partida antes de aprender (PPO)")
    epochs: int = Field(4, ge=1, le=50, description="Pasadas sobre cada lote de experiencia (PPO)")
    clip: float = Field(0.2, gt=0, le=1, description="Recorte de la razón de políticas (PPO)")
    gae_lambda: float = Field(0.95, ge=0, le=1, description="λ de GAE (PPO)")
    entropy: float = Field(0.01, ge=0, le=1, description="Bono de entropía: premia explorar (PPO)")
    # neuroevolution
    population: int = Field(50, ge=4, le=1000, description="Población (neuroevolución)")
    elites: int = Field(5, ge=1, le=100, description="Élite que pasa intacta (neuroevolución)")
    sigma: float = Field(0.1, gt=0, le=2, description="Tamaño de la mutación σ (neuroevolución)")
    generations: int = Field(40, ge=1, le=5000, description="Generaciones (neuroevolución)")
    episodes: int = Field(2, ge=1, le=20, description="Partidas por individuo (neuroevolución)")

    replay_every: float = Field(4.0, ge=1, le=120, description="Segundos entre repeticiones en vivo")
    threads: int = Field(2, ge=1, le=8, description="Hilos de CPU")
    seed: int = Field(0, ge=0, le=2**31 - 1)


def uses_gpu(_cfg: Config) -> bool:
    return False


ALGOS = {"dqn": agents.DQN, "ppo": agents.PPO, "neuro": agents.Neuro}
OUT_KIND = {"dqn": "q", "ppo": "prob", "neuro": "logits"}


def run(cfg: Config, device: str, tel: Telemetry, run_dir: Path, inputs: dict | None = None) -> dict:
    import torch

    torch.set_num_threads(cfg.threads)
    env_cls = envs.ENVS[cfg.env]
    agent = ALGOS[cfg.algo](env_cls, cfg, cfg.seed)
    show_env = env_cls(cfg.seed + 777)
    header = {"env": cfg.env, "meta": env_cls.meta(), "actions": env_cls.ACTIONS, "features": env_cls.FEATURES,
              "out_kind": OUT_KIND[cfg.algo], "algo": cfg.algo}
    last: dict = {}
    tel.status("running", device="cpu")
    tel.log(f"{envs.NAMES[cfg.env]} · {cfg.algo.upper()} · red {env_cls.OBS} → {' → '.join(map(str, cfg.hidden))} → "
            f"{len(env_cls.ACTIONS)}")

    def replay(step: int) -> None:
        ep = agents.play(show_env, agent.policy)
        last["episode"] = {**header, "step": step, **ep}
        tel.send("episode", last["episode"])

    next_replay = [time.monotonic() + 1.0]

    def on_tick(step: int) -> None:
        if time.monotonic() >= next_replay[0]:
            replay(step)
            next_replay[0] = time.monotonic() + cfg.replay_every

    t0 = time.monotonic()
    try:
        agent.train(tel, cfg.steps, on_tick)
    except StopJob:
        torch.save(agent.state(), run_dir / "policy.pt")
        raise
    torch.save(agent.state(), run_dir / "policy.pt")
    replay(cfg.steps if cfg.algo != "neuro" else cfg.generations)

    # evaluation: the greedy policy on fresh games
    returns = []
    for i in range(10):
        ev_env = env_cls(cfg.seed + 10_000 + i)
        returns.append(agents.play(ev_env, agent.policy, max_frames=2000)["total"])
    report = {"type": "rl", "env": cfg.env, "algo": cfg.algo, "eval_returns": returns,
              "eval_mean": round(float(np.mean(returns)), 3), "eval_std": round(float(np.std(returns)), 3),
              "seconds": round(time.monotonic() - t0, 1)}
    if cfg.algo == "neuro":
        last["population"] = {"history": [[h[0], float(np.mean(h)), h[-1]] for h in agent.history],
                              "fitness": agent.history[-1] if agent.history else [], "elites": cfg.elites,
                              "generation": len(agent.history)}
    (run_dir / "eval.json").write_text(json.dumps(report), encoding="utf-8")
    (run_dir / "visuals.json").write_text(json.dumps(last), encoding="utf-8")
    return {"eval_return": report["eval_mean"], "seconds": report["seconds"]}

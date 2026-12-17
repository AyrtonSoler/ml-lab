"""Trains the agent again, outside ML Lab, the way the lab trained it. Needs PyTorch and numpy.

    python train.py [--out retrained]

train_config.json holds this run's settings: the game, the algorithm (DQN, PPO or neuroevolution) and its
parameters, the network's layers and the seed. Edit it to try others. agents.py is the lab's training code and
envs.py the games. The result is a complete copy of this folder in --out with the new policy.pt; with the same
settings the agent comes out the same as in the lab.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import agents  # noqa: E402
import envs  # noqa: E402

CONFIG = json.loads((HERE / "train_config.json").read_text(encoding="utf-8"))


class Console:
    """What the training code reports to: the lab draws it live; here it is printed every few seconds."""

    def __init__(self):
        self.params: dict = {}
        self.last = 0.0

    def poll(self) -> None:
        pass

    def metric(self, step: int, **vals) -> None:
        if time.monotonic() - self.last >= 3:
            self.last = time.monotonic()
            print(f"{step:>8}  " + "  ".join(f"{k} {v:.4g}" for k, v in vals.items()
                                            if isinstance(v, float | int)))

    def send(self, channel: str, payload: dict) -> None:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "retrained"), help="folder for the new agent (default: retrained)")
    a = ap.parse_args()
    cfg = CONFIG
    torch.set_num_threads(cfg["threads"])
    env_cls = envs.ENVS[cfg["env"]]
    agent = agents.ALGOS[cfg["algo"]](env_cls, SimpleNamespace(**cfg), cfg["seed"])
    print(f"{envs.NAMES[cfg['env']]} · {cfg['algo'].upper()} · net {env_cls.OBS} -> "
          f"{' -> '.join(map(str, cfg['hidden']))} -> {len(env_cls.ACTIONS)}")
    agent.train(Console(), cfg["steps"], lambda step: None)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for src in HERE.iterdir():
        if src.is_file() and src.suffix in (".py", ".txt", ".md", ".json"):
            if src.resolve() != (out / src.name).resolve():
                shutil.copy2(src, out / src.name)
    torch.save(agent.state(), out / "policy.pt")
    returns = [agents.play(env_cls(cfg["seed"] + 10_000 + i), agent.policy, max_frames=2000)["total"]
               for i in range(10)]  # the greedy policy on 10 fresh games, as the lab scores it
    print(f"mean reward over 10 games: {np.mean(returns):.3f} (± {np.std(returns):.3f}); saved to {out}")


if __name__ == "__main__":
    main()

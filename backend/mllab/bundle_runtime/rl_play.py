"""Play the lab's game with the exported agent. Needs PyTorch and numpy.

In Python:
    from play import load_agent, play_game
    agent, env_cls = load_agent()
    env = env_cls(seed=1)
    obs = env.reset()
    action = agent.act(obs)              # the action the agent picks (greedy: no exploration)
    game = play_game(agent, env_cls(2))  # one whole game: total reward, length and every frame

envs.py holds the three games (numpy only, the same as in the lab): reset() -> observation,
step(action) -> (observation, reward, done), frame() -> a picture of the state as a dict.

From a terminal:
    python play.py                 10 games, the total reward of each
    python play.py --games 3 --seed 100
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import agents  # noqa: E402
import envs  # noqa: E402


class Agent:
    def __init__(self, inner):
        self.inner = inner

    def act(self, obs) -> int:
        return self.inner.policy(obs)[0]

    def outputs(self, obs) -> list[float]:
        """What the network says about each action: Q-values (DQN), probabilities (PPO) or scores (neuroevolution)."""
        return self.inner.policy(obs)[1]


def load_agent(folder: str | Path = HERE):
    folder = Path(folder)
    cfg = json.loads((folder / "train_config.json").read_text(encoding="utf-8"))
    env_cls = envs.ENVS[cfg["env"]]
    small = {**cfg, "buffer": 1, "population": 1}  # the agent is only used to act: no replay buffer or population
    inner = agents.ALGOS[cfg["algo"]](env_cls, SimpleNamespace(**small), cfg["seed"])
    inner.load_state(torch.load(folder / "policy.pt", map_location="cpu", weights_only=True))
    return Agent(inner), env_cls


def play_game(agent: Agent, env, max_frames: int = 2000) -> dict:
    return agents.play(env, agent.inner.policy, max_frames=max_frames)


def main(argv: list[str]) -> None:
    def opt(name: str, default: int) -> int:
        return int(argv[argv.index(name) + 1]) if name in argv else default

    agent, env_cls = load_agent()
    games, seed = opt("--games", 10), opt("--seed", 10_000)
    totals = []
    for i in range(games):
        g = play_game(agent, env_cls(seed + i))
        totals.append(g["total"])
        print(f"game {i + 1}: total reward {g['total']}, {g['length']} steps")
    print(f"mean {sum(totals) / len(totals):.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])

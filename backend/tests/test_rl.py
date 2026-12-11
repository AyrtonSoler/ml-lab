"""Reinforcement learning: environments, the three algorithms and the job's live replay."""

import json

import numpy as np
import pytest

from mllab.jobs import rl
from mllab.rl import agents, envs


class Tel:
    def __init__(self):
        self.params, self.metrics, self.channels = {}, [], {}

    def poll(self):
        pass

    def metric(self, step, **kw):
        self.metrics.append((step, kw))

    def send(self, channel, payload):
        json.dumps(payload)  # every frame must be JSON-serializable
        self.channels.setdefault(channel, []).append(payload)

    def status(self, *a, **k):
        pass

    def log(self, _t):
        pass


@pytest.mark.parametrize("key", list(envs.ENVS))
def test_envs_are_deterministic_and_well_formed(key):
    cls = envs.ENVS[key]
    runs = []
    for _ in range(2):
        e, rng = cls(3), np.random.default_rng(1)
        o, trace = e.reset(), []
        for _ in range(200):
            assert o.shape == (cls.OBS,) and o.dtype == np.float32 and np.isfinite(o).all()
            o, r, done = e.step(int(rng.integers(len(cls.ACTIONS))))
            trace.append((round(float(r), 4), done, json.dumps(e.frame())))
            if done:
                o = e.reset()
        runs.append(trace)
    assert runs[0] == runs[1]
    assert len(cls.FEATURES) == cls.OBS


def test_snake_dies_on_wall_and_grows_on_food():
    s = envs.Serpiente(0)
    s.reset()
    s.food = (s.body[0][0] + 1, s.body[0][1])
    _, r, done = s.step(0)
    assert r == 10 and len(s.body) == 4 and not done
    for _ in range(20):
        _, r, done = s.step(0)
        if done:
            break
    assert done and r == -10


def test_neuroevolution_balances_the_pole(tmp_path):
    tel = Tel()
    out = rl.run(rl.Config(env="pendulo", algo="neuro", hidden=[16], generations=12, population=30), "cpu", tel,
                 tmp_path)
    assert out["eval_return"] > 150, out
    pop = tel.channels["population"][-1]
    assert len(pop["fitness"]) == 30 and pop["fitness"] == sorted(pop["fitness"], reverse=True)
    ep = tel.channels["episode"][-1]
    assert ep["out_kind"] == "logits" and ep["frames"][0]["acts"] and "x" in ep["frames"][0]["s"]
    assert (tmp_path / "policy.pt").is_file() and json.loads((tmp_path / "eval.json").read_text())["type"] == "rl"


def test_ppo_learns_cartpole(tmp_path):
    tel = Tel()
    out = rl.run(rl.Config(env="pendulo", algo="ppo", steps=60_000, lr=3e-4), "cpu", tel, tmp_path)
    assert out["eval_return"] > 150, out
    assert {"policy_loss", "value_loss", "entropy"} <= set(tel.metrics[-1][1])
    f = tel.channels["episode"][-1]["frames"][0]
    assert abs(sum(f["out"]) - 1) < 1e-3 and "v" in f


def test_dqn_runs_and_reports(tmp_path):
    tel = Tel()
    rl.run(rl.Config(env="atrapa", algo="dqn", steps=4000, warmup=500, eps_decay=3000), "cpu", tel, tmp_path)
    vals = [m for _, m in tel.metrics if "loss" in m]
    assert vals and vals[-1]["epsilon"] == pytest.approx(0.05)
    ep = tel.channels["episode"][-1]
    assert len(ep["frames"][0]["out"]) == 3 and ep["meta"] == {"w": 9, "h": 12}


def test_play_records_a_whole_episode():
    e = envs.Pendulo(0)
    ep = agents.play(e, lambda o: (0, [1.0, 0.0], [[0.0]], None))  # always push left: falls quickly
    assert 5 < ep["length"] < 100 and not ep["truncated"]


def test_rl_job_api(app_client):
    from .conftest import GUEST_PW, login

    login(app_client, "guest", GUEST_PW)
    bad = app_client.post("/api/jobs", json={"kind": "rl", "config": {"env": "otro"}})
    assert bad.status_code == 422
    r = app_client.post("/api/jobs", json={"kind": "rl", "config": {"env": "pendulo", "algo": "neuro",
                                                                      "generations": 2, "population": 6}})
    assert r.status_code == 201 and r.json()["device"] == "cpu"

"""Small environments written for the lab (numpy only, deterministic given a seed).

Every environment exposes the same tiny API:
  reset() -> obs                      obs: float32 vector of size OBS
  step(action) -> (obs, reward, done)
  frame() -> dict                     a compact, JSON-friendly picture of the state for the browser replay

  pendulo   balance a pole on a cart by pushing it left or right (classic control physics)
  serpiente a snake on a grid that grows when it eats; it dies if it hits a wall or itself
  atrapa    move a basket to catch falling fruit and dodge rocks
"""

from __future__ import annotations

import math

import numpy as np


class Pendulo:
    """Cart-pole with the standard equations of motion (Barto, Sutton & Anderson, 1983)."""

    OBS, ACTIONS = 4, ["left", "right"]
    FEATURES = ["position", "velocity", "angle", "angular velocity"]
    MAX_STEPS = 500
    G, M_CART, M_POLE, HALF_LEN, FORCE, DT = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02
    X_LIMIT, ANGLE_LIMIT = 2.4, 12 * math.pi / 180

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.s = np.zeros(4)
        self.t = 0

    def reset(self) -> np.ndarray:
        self.s = self.rng.uniform(-0.05, 0.05, 4)
        self.t = 0
        return self.obs()

    def obs(self) -> np.ndarray:
        return (self.s / np.array([2.4, 3.0, 0.21, 3.5])).astype(np.float32)

    def step(self, a: int):
        x, v, th, w = self.s
        f = self.FORCE if a == 1 else -self.FORCE
        total = self.M_CART + self.M_POLE
        pml = self.M_POLE * self.HALF_LEN
        cos, sin = math.cos(th), math.sin(th)
        tmp = (f + pml * w * w * sin) / total
        acc_th = (self.G * sin - cos * tmp) / (self.HALF_LEN * (4 / 3 - self.M_POLE * cos * cos / total))
        acc_x = tmp - pml * acc_th * cos / total
        x, v = x + self.DT * v, v + self.DT * acc_x
        th, w = th + self.DT * w, w + self.DT * acc_th
        self.s = np.array([x, v, th, w])
        self.t += 1
        fell = abs(x) > self.X_LIMIT or abs(th) > self.ANGLE_LIMIT
        return self.obs(), 0.0 if fell else 1.0, fell or self.t >= self.MAX_STEPS

    def frame(self) -> dict:
        return {"x": round(float(self.s[0]), 4), "th": round(float(self.s[2]), 4)}

    @staticmethod
    def meta() -> dict:
        return {"x_limit": Pendulo.X_LIMIT, "angle_limit": Pendulo.ANGLE_LIMIT}


class Serpiente:
    """Snake on an N×N grid. Observation: danger ahead/left/right, current direction, where the food is."""

    OBS, ACTIONS = 11, ["straight", "turn left", "turn right"]
    FEATURES = ["danger ahead", "danger left", "danger right", "moving ↑", "moving →", "moving ↓", "moving ←",
                "food ↑", "food →", "food ↓", "food ←"]
    N = 12
    DIRS = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # up, right, down, left (x, y)

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> np.ndarray:
        c = self.N // 2
        self.body = [(c, c), (c - 1, c), (c - 2, c)]
        self.d = 1
        self.hunger = 0
        self.score = 0
        self._food()
        return self.obs()

    def _food(self) -> None:
        free = [(x, y) for x in range(self.N) for y in range(self.N) if (x, y) not in set(self.body)]
        self.food = free[int(self.rng.integers(len(free)))] if free else self.body[0]

    def _hit(self, p) -> bool:
        return not (0 <= p[0] < self.N and 0 <= p[1] < self.N) or p in self.body[:-1]

    def obs(self) -> np.ndarray:
        hx, hy = self.body[0]

        def ahead(d):
            dx, dy = self.DIRS[d % 4]
            return float(self._hit((hx + dx, hy + dy)))

        fx, fy = self.food
        o = [ahead(self.d), ahead(self.d - 1), ahead(self.d + 1)]
        o += [float(self.d == i) for i in range(4)]
        o += [float(fy < hy), float(fx > hx), float(fy > hy), float(fx < hx)]
        return np.array(o, dtype=np.float32)

    def step(self, a: int):
        self.d = (self.d + (0, -1, 1)[a]) % 4
        dx, dy = self.DIRS[self.d]
        head = (self.body[0][0] + dx, self.body[0][1] + dy)
        self.hunger += 1
        if self._hit(head):
            return self.obs(), -10.0, True
        self.body.insert(0, head)
        if head == self.food:
            self.score += 1
            self.hunger = 0
            self._food()
            r = 10.0
        else:
            self.body.pop()
            r = -0.01
        starved = self.hunger > 60 + 6 * len(self.body)
        return self.obs(), (-5.0 if starved else r), starved

    def frame(self) -> dict:
        return {"body": [list(p) for p in self.body], "food": list(self.food), "score": self.score}

    @staticmethod
    def meta() -> dict:
        return {"n": Serpiente.N}


class Atrapa:
    """A basket at the bottom of a W×H board. Fruit (+1) and rocks (-1) fall one row per step."""

    OBS, ACTIONS = 10, ["left", "stay", "right"]
    FEATURES = ["basket position"] + [f"item {i} {k}" for i in (1, 2, 3)
                                      for k in ("sideways", "height", "fruit or rock")]
    W, H, MAX_STEPS = 9, 12, 300

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> np.ndarray:
        self.x = self.W // 2
        self.items: list[list[int]] = []  # [x, y, kind] kind 1 = fruit, -1 = rock
        self.t = self.score = 0
        return self.obs()

    def obs(self) -> np.ndarray:
        o = [self.x / (self.W - 1) * 2 - 1]
        near = sorted(self.items, key=lambda it: -it[1])[:3]
        for i in range(3):
            if i < len(near):
                ix, iy, k = near[i]
                o += [(ix - self.x) / (self.W - 1), 1 - iy / (self.H - 1), float(k)]
            else:
                o += [0.0, 0.0, 0.0]
        return np.array(o, dtype=np.float32)

    def step(self, a: int):
        self.x = int(np.clip(self.x + a - 1, 0, self.W - 1))
        r = 0.0
        keep = []
        for it in self.items:
            it[1] += 1
            if it[1] == self.H - 1:
                if it[0] == self.x:
                    r += it[2]
                    self.score += it[2]
                continue
            keep.append(it)
        self.items = keep
        if self.t % 3 == 0:
            self.items.append([int(self.rng.integers(self.W)), 0, 1 if self.rng.random() < 0.65 else -1])
        self.t += 1
        return self.obs(), r, self.t >= self.MAX_STEPS

    def frame(self) -> dict:
        return {"x": self.x, "items": [list(it) for it in self.items], "score": self.score}

    @staticmethod
    def meta() -> dict:
        return {"w": Atrapa.W, "h": Atrapa.H}


ENVS = {"pendulo": Pendulo, "serpiente": Serpiente, "atrapa": Atrapa}
NAMES = {"pendulo": "Cart and pole", "serpiente": "Snake", "atrapa": "Catch"}

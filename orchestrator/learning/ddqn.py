"""Small CPU Double DQN. Fixed-width public histories, legal moves, paired sample pools."""

from dataclasses import dataclass

import numpy as np

from orchestrator.selection.core import Budget, fit, world, write

# 3x3 budgets. Hold out an interior and an edge point. The interior one
# is action-equivalent to the seen (4, 4) under the default costs.
GRID = [(c, m) for c in (3, 4, 5) for m in (2, 3, 4)]
HELD = [(4, 3), (5, 3)]
SEEN = [b for b in GRID if b not in HELD]
ACTIONS = 6  # 0:D 1:A 2:B 3:C 4:predict 0 5:predict 1
# 3 slots x (four node ids + six observation symbols)
WIDTH = 33
DEFAULT_COSTS = Budget().costs


@dataclass
class State:
    x: np.ndarray
    used: np.ndarray
    left: np.ndarray
    depth: np.ndarray
    costs: tuple = DEFAULT_COSTS

    @classmethod
    def initial(cls, budgets, costs=DEFAULT_COSTS):
        n = len(budgets)
        return cls(
            np.zeros((n, WIDTH), np.float32),
            np.zeros((n, 4), bool),
            np.array(budgets, int),
            np.zeros(n, int),
            costs,
        )

    def observe(self):
        self.x[:, -3:-1] = self.left / [5, 4]
        self.x[:, -1] = (3 - self.depth) / 3
        return self.x.copy()

    def mask(self):
        legal = (~self.used) & (self.depth[:, None] < 3)
        for i, (c, m) in enumerate(self.costs):
            legal[:, i] &= (self.left[:, 0] >= c) & (self.left[:, 1] >= m)
        legal[:, 0] &= self.depth == 0
        return np.column_stack([legal, np.ones((len(legal), 2), bool)])

    def step(self, a, messages):
        if np.any(a < 0) or np.any(a >= ACTIONS):
            raise ValueError("action out of range")
        if not self.mask()[np.arange(len(a)), a].all():
            raise ValueError("illegal action")
        ids = np.flatnonzero(a < 4)
        act = a[ids]
        val = messages[ids, act]
        if np.any((val < 0) | (val >= 6)):
            raise ValueError("unexpected signal")
        slot = self.depth[ids] * 10
        self.x[ids, slot + act] = 1
        self.x[ids, slot + 4 + val] = 1
        self.used[ids, act] = True
        self.left[ids] -= np.asarray(self.costs)[act]
        self.depth[ids] += 1


def weights(rng, width=WIDTH, actions=ACTIONS):
    return [
        rng.normal(0, 0.18, (width, 48)).astype("f"),
        np.zeros(48, "f"),
        rng.normal(0, 0.08, (48, actions)).astype("f"),
        np.zeros(actions, "f"),
    ]


def predict(w, x):
    return np.maximum(0, x @ w[0] + w[1]) @ w[2] + w[3]


def greedy(w, x, mask):
    return np.where(mask, predict(w, x), -np.inf).argmax(1)


def targets(online, target, x, mask, reward, done):
    chosen = greedy(online, x, mask)
    return reward + (~done) * predict(target, x)[np.arange(len(x)), chosen]


def update(w, m, v, x, actions, y, t):
    # Gradient of mean half-squared TD error, Adam, no gradient through target.
    h = np.maximum(0, x @ w[0] + w[1])
    d = h @ w[2] + w[3]
    idx = np.arange(len(x))
    err = (d[idx, actions] - y) / len(x)
    d.fill(0)
    d[idx, actions] = err
    dh = (d @ w[2].T) * (h > 0)
    for i, g in enumerate((x.T @ dh, dh.sum(0), h.T @ d, d.sum(0))):
        m[i] = 0.9 * m[i] + 0.1 * g
        v[i] = 0.999 * v[i] + 0.001 * g * g
        w[i] -= 0.003 * (m[i] / (1 - 0.9**t)) / (np.sqrt(v[i] / (1 - 0.999**t)) + 1e-8)


def evaluate(w, bank, budget, costs=DEFAULT_COSTS):
    n = len(bank.y)
    s = State.initial([budget] * n, costs)
    active = np.ones(n, bool)
    pred = np.full(n, -1)
    for _ in range(4):
        a = greedy(w, s.observe(), s.mask())
        end = (a >= 4) & active
        pred[end] = a[end] - 4
        active[end] = False
        if not active.any():
            break
        s.step(np.where(active, a, 4), bank.msg)
    assert not active.any()
    return bank.w @ np.column_stack([bank.y == pred, np.asarray(budget) - s.left])


def train(
    pool, valid, budgets, seed, steps, price=(0.0, 0.0), batch=64, costs=DEFAULT_COSTS
):
    """Each step collects a batch of legal transitions. Replay FIFO of 128 batches."""
    if steps < 8:
        raise ValueError("too few steps")
    rng = np.random.default_rng(seed)
    w = weights(rng)
    target = [p.copy() for p in w]
    m, v = ([np.zeros_like(p) for p in w] for _ in range(2))
    budgets = np.asarray(budgets)

    def new_b(n):
        return budgets[rng.integers(len(budgets), size=n)]

    n = len(pool.y)
    ids = rng.integers(n, size=batch)
    s = State.initial(new_b(batch), costs)
    memory = None
    best = None
    used = np.zeros(n, bool)
    for t in range(1, steps + 1):
        used[ids] = True
        x = s.observe()
        mask = s.mask()
        a = greedy(w, x, mask)
        random = np.where(mask, rng.random(mask.shape), -1).argmax(1)
        a = np.where(rng.random(batch) < max(0.05, 1 - t / (steps * 0.8)), random, a)
        done = a >= 4
        before = s.left.copy()
        s.step(a, pool.msg[ids])
        reward = np.where(
            done, a - 4 == pool.y[ids], -((before - s.left) @ price)
        ).astype("f")
        data = (x, a, reward, s.observe(), s.mask(), done)
        if memory is None:
            memory = [np.empty((128 * batch, *z.shape[1:]), z.dtype) for z in data]
        for buf, arr in zip(memory, data):
            i = (t - 1) % 128 * batch
            buf[i : i + batch] = arr
        idx = rng.integers(min(t, 128) * batch, size=128)
        xx, aa, rr, nx, legal, end = [z[idx] for z in memory]
        update(w, m, v, xx, aa, targets(w, target, nx, legal, rr, end), t)
        if t % 50 == 0:
            target = [p.copy() for p in w]
        ids[done] = rng.integers(n, size=done.sum())
        s.x[done] = 0
        s.depth[done] = 0
        s.used[done] = False
        s.left[done] = new_b(done.sum())
        if t % max(1, steps // 4) == 0 or t == steps:
            acc, c, k = np.mean([evaluate(w, valid, b, costs) for b in budgets], axis=0)
            score = (acc - price[0] * c - price[1] * k, -c, -k)
            if best is None or score > best[0]:
                best = score, [p.copy() for p in w], t
    return best[1], best[2], int(used.sum())


def run(path, seeds=5, steps=384, sizes=(400, 1200, 4000), prices=((0.0, 0.0),)):
    saved = {}
    source = world(0.95, 0.65)
    domains = {"iid": source, "shift": world(0.65, 0.85, offset=0.03, shared=0.4)}
    dp = {
        (name, b): fit(bank, Budget(*b), 3).stats[0]
        for name, bank in domains.items()
        for b in GRID
    }
    valid = source.sample(1000, np.random.default_rng(401))
    rows = []
    for seed in range(seeds):
        for size in sizes:
            pool = source.sample(size, np.random.default_rng(seed + 1000))
            for price in prices:
                models = {}
                for group, buds in [("shared", SEEN)] + [(str(b), [b]) for b in GRID]:
                    rounds = steps * len(buds)
                    w, t, u = train(pool, valid, buds, seed + 73, rounds, price)
                    models[group] = w, t, u, rounds * 64
                    if seed == 0 and size == max(sizes) and price == (0.0, 0.0):
                        for index, tensor in enumerate(w):
                            saved[f"{group}_{index}"] = tensor
                for b in GRID:
                    donor = min(
                        (d for d in SEEN if d[0] <= b[0] and d[1] <= b[1]),
                        key=lambda d: sum(np.subtract(b, d)),
                    )
                    cases = {
                        "shared": "shared",
                        "retrained" if b in HELD else "independent": str(b),
                    }
                    if b in HELD:
                        cases["transfer"] = str(donor)
                    for method, g in cases.items():
                        w, t, u, interactions = models[g]
                        for name, bank in domains.items():
                            acc, c, m = evaluate(w, bank, b)
                            rows.append(
                                {
                                    "domain": name,
                                    "seed": seed,
                                    "pool": size,
                                    "price_c": price[0],
                                    "price_m": price[1],
                                    "C": b[0],
                                    "M": b[1],
                                    "split": "held" if b in HELD else "seen",
                                    "method": method,
                                    "source": g,
                                    "model_steps": interactions,
                                    "visited_items": u,
                                    "checkpoint": t,
                                    "accuracy": acc,
                                    "compute": c,
                                    "communication": m,
                                    "dp": dp[name, b],
                                    "loss": dp[name, b] - acc,
                                }
                            )
            print("seed", seed, "items", size, flush=True)
    write(path, rows)
    if saved:
        np.savez_compressed(path.with_suffix(".npz"), **saved)
    return rows


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(
        args.out, steps=768, prices=((0.0, 0.0), (0.02, 0.0), (0.0, 0.03), (0.01, 0.02))
    )

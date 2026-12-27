"""C3: five callable binary experts, four calls, and held-out budget transfer."""

import argparse
import csv
import itertools
import json
from collections import Counter
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from orchestrator.learning.ddqn import greedy, predict, update, weights

# Fixed reply widths include protocol overhead; each reply carries one binary symbol.
COST = (1, 1, 1, 2, 3)
CALL_CAP = 4
CALLS = range(len(COST))
STOP = (5, 6)
SOURCE = (3, 8)
HELD = 5
REGIME_WEIGHTS = (4, 3, 3)
ACCURACY = ((94, 55, 52, 85, 67), (54, 93, 56, 72, 84), (56, 53, 94, 64, 89))
DENOMINATOR = 2 * sum(REGIME_WEIGHTS) * 100 ** len(COST)
BEHAVIORS = {"uniform": 0.0, "stop-biased": 0.45}
RESPONSES = tuple(itertools.product(range(2), repeat=len(COST)))
History = tuple[tuple[int, int], ...]


@dataclass
class Layout:
    keys: list[tuple[int, History]]
    x: np.ndarray
    legal: np.ndarray
    successor: np.ndarray


def moves(budget, history):
    spent = sum(COST[a] for a, _ in history)
    seen = {a for a, _ in history}
    return (
        tuple(
            a
            for a in CALLS
            if a not in seen and len(history) < CALL_CAP and spent + COST[a] <= budget
        )
        + STOP
    )


def layout(budgets):
    keys = [(b, ()) for b in budgets]
    for b, h in keys:
        keys.extend((b, h + ((a, z),)) for a in moves(b, h)[:-2] for z in range(2))
    ids = {key: i for i, key in enumerate(keys)}
    # A signed expert slot encodes its binary response; slot position preserves order.
    x = np.zeros((len(keys), CALL_CAP * len(COST) + 2), np.float32)
    legal = np.zeros((len(keys), len(COST) + len(STOP)), bool)
    nxt = np.full((*legal.shape, 2), -1, np.int32)
    for i, (b, h) in enumerate(keys):
        spent = 0
        for j, (a, z) in enumerate(h):
            x[i, len(COST) * j + a] = 1 if z else -1
            spent += COST[a]
        x[i, -2:] = (b / max(SOURCE), (b - spent) / max(SOURCE))
        acts = moves(b, h)
        legal[i, list(acts)] = True
        for a in acts[:-2]:
            nxt[i, a] = [ids[b, h + ((a, z),)] for z in range(2)]
    return Layout(keys, x, legal, nxt)


@cache
def mass(evidence, y):
    return sum(
        prior * prod_likelihood(evidence, y, acc)
        for prior, acc in zip(REGIME_WEIGHTS, ACCURACY, strict=True)
    ) * 100 ** (len(COST) - len(evidence))


def prod_likelihood(evidence, y, acc):
    out = 1
    for a, z in evidence:
        out *= acc[a] if z == y else 100 - acc[a]
    return out


def exact(budget):
    """Integer Bellman recursion on unordered evidence, maximizing accuracy."""

    @cache
    def solve(h):
        scores = [(mass(h, y), a) for y, a in enumerate(STOP)]
        for a in moves(budget, h)[:-2]:
            scores.append(
                (sum(solve(tuple(sorted((*h, (a, z)))))[0] for z in range(2)), a)
            )
        return max(scores, key=lambda score: score[0])

    return solve(())[0], lambda h: solve(tuple(sorted(h)))[1]


def world_mass(regime, y, responses):
    p = REGIME_WEIGHTS[regime]
    for a, z in enumerate(responses):
        q = ACCURACY[regime][a]
        p *= q if z == y else 100 - q
    return p


def replay(budget, policy):
    """Independently replay every complete world with integer probability mass."""
    total = wins = calls = bits = peak = 0
    visits = Counter()
    for regime in range(len(REGIME_WEIGHTS)):
        for y, responses in itertools.product(range(2), RESPONSES):
            p = world_mass(regime, y, responses)
            total += p
            h = ()
            visited, cost = set(), 0
            while True:
                visits[h] += p
                a = policy(h)
                if a in STOP:
                    wins += p * (a == STOP[y])
                    calls += p * len(visited)
                    bits += p * cost
                    peak = max(peak, len(visited))
                    break
                if (
                    a not in CALLS
                    or a in visited
                    or len(visited) >= CALL_CAP
                    or cost + COST[a] > budget
                ):
                    raise ValueError(
                        f"illegal replay action {a} at budget {budget}, history {h}"
                    )
                cost += COST[a]
                visited.add(a)
                h += ((a, responses[a]),)
    if total != DENOMINATOR:
        raise RuntimeError("world probabilities do not sum to one")
    return {
        "wins": wins,
        "calls": calls / total,
        "bits": bits / total,
        "peak_calls": peak,
    }, visits


def best_open_loop(budget):
    """Best fixed subset via full worlds and its Bayes terminal classifier."""
    winner = 0
    for k in range(CALL_CAP + 1):
        for subset in itertools.combinations(CALLS, k):
            if sum(COST[a] for a in subset) > budget:
                continue
            obs = {}
            for regime in range(len(REGIME_WEIGHTS)):
                for y, responses in itertools.product(range(2), RESPONSES):
                    key = tuple(responses[a] for a in subset)
                    obs.setdefault(key, [0, 0])[y] += world_mass(regime, y, responses)
            winner = max(winner, sum(map(max, obs.values())))
    return winner


def collect(l, budgets, seed, n, stop_bias):
    """Use paired per-episode world/action tapes; retain equal transitions per budget."""
    if n % len(budgets) or n < len(budgets):
        raise ValueError("log size must be a positive multiple of source budget count")
    per_budget = n // len(budgets)
    logs = []
    actions = np.array(
        [
            np.flatnonzero(row).tolist() + [-1] * (len(row) - row.sum())
            for row in l.legal
        ]
    )
    action_count = l.legal.sum(1)
    for i, b in enumerate(budgets):
        rng = np.random.default_rng(np.random.SeedSequence((seed, i, 1001)))
        y = rng.integers(2, size=per_budget)
        regime = rng.choice(
            len(REGIME_WEIGHTS),
            per_budget,
            p=np.array(REGIME_WEIGHTS) / sum(REGIME_WEIGHTS),
        )
        correct = (
            rng.integers(100, size=(per_budget, len(COST))) < np.array(ACCURACY)[regime]
        )
        responses = np.where(correct, y[:, None], 1 - y[:, None])
        u = rng.random((per_budget, CALL_CAP + 1))
        bias = rng.random(u.shape)
        records = np.full((per_budget, CALL_CAP + 1, 4), -1, np.int32)
        states = np.full(per_budget, l.keys.index((b, ())), np.int32)
        for d in range(CALL_CAP + 1):
            ids = np.flatnonzero(states >= 0)
            s = states[ids]
            a = np.where(
                bias[ids, d] < stop_bias,
                STOP[0] + (u[ids, d] * len(STOP)).astype(int),
                actions[s, (u[ids, d] * action_count[s]).astype(int)],
            )
            is_call = a < len(COST)
            z = responses[ids, np.minimum(a, len(COST) - 1)]
            nxt = l.successor[s, a, z]
            reward = (~is_call) & (a == STOP[0] + y[ids])
            records[ids, d] = np.column_stack((s, a, reward, nxt))
            states[ids] = nxt
        present = records[:, :, 0] >= 0
        logs.append(records[present][:per_budget])
    # Same replay index also selects the same source budget across behavior arms.
    return np.stack(logs, axis=1).reshape(n, 4)


def empirical_stats(l, log):
    by_state = np.zeros((*l.legal.shape, 2), dtype=np.int64)
    s, a, r, ns = log.T
    is_call = ns >= 0
    z = r.copy()
    z[is_call] = ns[is_call] == l.successor[s[is_call], a[is_call], 1]
    np.add.at(by_state, (s, a, z), 1)
    pooled = {}
    for (_, h), counts in zip(l.keys, by_state, strict=True):
        if h in pooled:
            pooled[h] += counts
        else:
            pooled[h] = counts.copy()
    return by_state, pooled


def empirical_dp(pooled, budget):
    """Pool ordered histories across source budgets; no target data."""

    @cache
    def solve(h):
        counts = pooled.get(h)
        scores = []
        for y, a in enumerate(STOP):
            observations = counts[a] if counts is not None else (0, 0)
            total = sum(observations)
            scores.append((observations[1] / total if total else 0.5, a))
        if counts is not None:
            for a in moves(budget, h)[:-2]:
                total = counts[a].sum()
                if total:
                    scores.append(
                        (
                            sum(
                                (n / total) * solve(h + ((a, z),))[0]
                                for z, n in enumerate(counts[a])
                                if n
                            ),
                            a,
                        )
                    )
        return max(scores, key=lambda score: score[0])

    return lambda h: solve(h)[1]


def digest(array):
    return sha256(np.asarray(array, dtype="<i4", order="C").tobytes()).hexdigest()


def train(l, log, empirical, seed, draws):
    initial = weights(
        np.random.default_rng(seed + 2001), l.x.shape[1], l.legal.shape[1]
    )
    counts = empirical.sum(axis=2)
    terminal_mean = (empirical[:, :, 1] / np.maximum(counts, 1)).astype(np.float32)
    models = {}
    for name in ("ddqn", "empirical-terminal"):
        w = [p.copy() for p in initial]
        target = [p.copy() for p in initial]
        m, v = ([np.zeros_like(p) for p in initial] for _ in range(2))
        for step, ids in enumerate(draws, 1):
            s, a, r, ns = log[ids].T
            call = ns >= 0
            if name == "empirical-terminal":
                y = terminal_mean[s, a].copy()
            else:
                y = r.astype(np.float32)
            if call.any():
                successor = ns[call]
                nx = l.x[successor]
                chosen = greedy(w, nx, l.legal[successor])
                y[call] = predict(target, nx)[np.arange(len(chosen)), chosen]
            update(w, m, v, l.x[s], a, y, step)
            if step % 50 == 0:
                for dst, src in zip(target, w, strict=True):
                    dst[:] = src
        models[name] = w
    return models


def coverage(counts, reachable):
    n = counts.sum(axis=1)
    return {
        "histories": len(n),
        "seen_histories": int((n > 0).sum()),
        "rare_1_to_4_histories": int(((n >= 1) & (n < 5)).sum()),
        "pairs": int(reachable.sum()),
        "seen_pairs": int(((counts > 0) & reachable).sum()),
        "rare_1_to_4_pairs": int(((counts >= 1) & (counts < 5) & reachable).sum()),
    }


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out, seeds, n, updates):
    out.mkdir(parents=True, exist_ok=False)
    source = layout(SOURCE)
    metrics, covered, oracle_rows = [], [], []
    for seed in seeds:
        draws = np.random.default_rng(seed + 3001).integers(
            n, size=(updates, 128), dtype=np.int32
        )
        for behavior, bias in BEHAVIORS.items():
            log = collect(source, SOURCE, seed, n, bias)
            by_state, pooled = empirical_stats(source, log)
            models = train(source, log, by_state, seed, draws)
            stem = out / f"{seed}-{behavior}"
            np.savez_compressed(f"{stem}.npz", log=log, draws=draws)
            log_digest, replay_digest = digest(log), digest(draws)
            replayed = np.zeros_like(source.legal, dtype=np.int64)
            s, a = log[draws.ravel(), :2].T
            np.add.at(replayed, (s, a), 1)
            # Construct target layouts and compute ground truth only after training.
            for budget in (*SOURCE, HELD):
                space = layout((budget,))
                dp = empirical_dp(pooled, budget)
                histories = [h for _, h in space.keys]
                source_counts = {
                    h: by_state[i].sum(axis=1)
                    for i, (b, h) in enumerate(source.keys)
                    if b == budget
                }
                source_replay = {
                    h: replayed[i]
                    for i, (b, h) in enumerate(source.keys)
                    if b == budget
                }
                pool_counts = np.stack(
                    [
                        pooled.get(
                            h, np.zeros((len(COST) + len(STOP), 2), dtype=int)
                        ).sum(axis=1)
                        for h in histories
                    ]
                )
                for scope, c in (
                    (
                        "same-budget-log",
                        np.stack(
                            [
                                source_counts.get(
                                    h, np.zeros(space.legal.shape[1], int)
                                )
                                for h in histories
                            ]
                        ),
                    ),
                    (
                        "same-budget-replay",
                        np.stack(
                            [
                                source_replay.get(
                                    h, np.zeros(space.legal.shape[1], int)
                                )
                                for h in histories
                            ]
                        ),
                    ),
                    ("pooled-source-log", pool_counts),
                ):
                    for depth in range(CALL_CAP + 1):
                        mask = np.array([len(h) == depth for h in histories])
                        covered.append(
                            dict(
                                seed=seed,
                                behavior=behavior,
                                budget=budget,
                                scope=scope,
                                depth=depth,
                                **coverage(
                                    c[mask] * space.legal[mask], space.legal[mask]
                                ),
                            )
                        )
                optimum, oracle = exact(budget)
                oracle_result, oracle_visits = replay(budget, oracle)
                if oracle_result["wins"] != optimum:
                    raise RuntimeError("exact DP and full-world replay disagree")
                for h, p in oracle_visits.items():
                    a = oracle(h)
                    c = pooled.get(h)
                    oracle_rows.append(
                        {
                            "seed": seed,
                            "behavior": behavior,
                            "budget": budget,
                            "history": repr(h),
                            "mass_num": p,
                            "oracle_action": a,
                            "pooled_history": 0 if c is None else c.sum(),
                            "pooled_pair": 0 if c is None else c[a].sum(),
                            "same_budget_pair": source_counts[h][a]
                            if h in source_counts
                            else 0,
                        }
                    )
                choices = {
                    name: dict(
                        zip(histories, greedy(w, space.x, space.legal), strict=True)
                    )
                    for name, w in models.items()
                }
                policies = {
                    "oracle": oracle,
                    "empirical-dp": dp,
                    **{name: actions.__getitem__ for name, actions in choices.items()},
                }
                for name, policy in policies.items():
                    result, visits = replay(budget, policy)
                    gap = optimum - result["wins"]
                    if gap < 0:
                        raise RuntimeError("evaluated policy exceeded exact optimum")
                    unsupported_mass = sum(
                        p
                        for h, p in visits.items()
                        if h not in pooled or not pooled[h][policy(h)].sum()
                    )
                    metrics.append(
                        dict(
                            seed=seed,
                            behavior=behavior,
                            budget=budget,
                            held_out=budget == HELD,
                            method=name,
                            logged=n,
                            updates=updates if name in models else 0,
                            replay_draws=draws.size if name in models else 0,
                            log_digest=log_digest,
                            replay_digest=replay_digest,
                            first=policy(()),
                            accuracy=result["wins"] / DENOMINATOR,
                            optimum=optimum / DENOMINATOR,
                            gap=gap / DENOMINATOR,
                            gap_num=gap,
                            expected_pooled_unsupported_decisions=unsupported_mass
                            / DENOMINATOR,
                            **result,
                        )
                    )
                np.savez_compressed(
                    f"{stem}-budget-{budget}-policies.npz",
                    **{
                        name: np.array([policy(h) for h in histories], np.int8)
                        for name, policy in policies.items()
                    },
                )
    write_csv(out / "metrics.csv", metrics)
    write_csv(out / "coverage.csv", covered)
    write_csv(out / "oracle-path-coverage.csv", oracle_rows)
    with (out / "config.json").open("w") as f:
        json.dump(
            {
                "source": SOURCE,
                "held_out": HELD,
                "seeds": seeds,
                "log_size": n,
                "updates": updates,
                "batch": 128,
                "target_sync": 50,
                "denominator": DENOMINATOR,
                "costs": COST,
                "call_cap": CALL_CAP,
                "regime_weights": REGIME_WEIGHTS,
                "accuracy_percent": ACCURACY,
                "log_columns": [
                    "source_state_id",
                    "action_id",
                    "reward",
                    "successor_id_or_minus_one",
                ],
                "policy_order": "keys from layout((budget,))",
                "behavior_extra_stop_probability": BEHAVIORS,
                "best_open_loop_numerators": {
                    b: best_open_loop(b) for b in (*SOURCE, HELD)
                },
            },
            f,
            indent=2,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--transitions", type=int, default=65_536)
    parser.add_argument("--updates", type=int, default=5376)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    run(args.out, args.seeds, args.transitions, args.updates)


if __name__ == "__main__":
    main()

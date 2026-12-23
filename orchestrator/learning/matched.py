"""Compare tabular Double Q and DDQN on exactly the same replay minibatches."""

import argparse
from pathlib import Path

import numpy as np

from orchestrator.selection.core import Budget, fit, world, write
from orchestrator.learning.ddqn import State, greedy, targets, update, weights


def build(bank, budget):
    """Compile all public histories and transitions over the finite support."""
    sequences = [()]
    actions = []
    successors = []
    encodings = []
    for history in sequences:
        path = tuple(a for a, _ in history)
        allowed = budget.legal(path) + (4, 5)
        actions.append(np.isin(np.arange(6), allowed))
        next_ids = np.zeros((len(bank.y), 6), dtype=np.int32)
        state = State.initial([(budget.c, budget.m)])
        for act, value in history:
            observed = np.zeros((1, 4), dtype=int)
            observed[0, act] = value
            state.step(np.array([act]), observed)
        encodings.append(state.observe()[0])
        for a in allowed:
            if a >= 4:
                continue
            for value in np.unique(bank.msg[:, a]):
                child = history + ((a, int(value)),)
                next_ids[bank.msg[:, a] == value, a] = len(sequences)
                sequences.append(child)
        successors.append(next_ids)
    return sequences, np.array(encodings), np.array(actions), np.array(successors)


def sample_log(bank, allowed, successor, pool, rng, updates):
    """Uniform legal actions, episode restarts from the shared training pool."""
    batch = 64
    state = np.zeros(batch, dtype=np.int32)
    items = rng.choice(pool, batch)
    columns = []
    for _ in range(updates):
        action = np.where(allowed[state], rng.random((batch, 6)), -1).argmax(1)
        end = action >= 4
        reward = (end & (bank.y[items] == action - 4)).astype("f")
        after = successor[state, items, action]
        columns.append(np.column_stack((state, action, reward, after, end)))
        state = after
        items[end] = rng.choice(pool, end.sum())
    return np.concatenate(columns).astype(np.int32).T


def evaluate(policy, bank, item_ids, sequences, successors, budget):
    state = np.zeros(len(item_ids), int)
    done = np.zeros(len(item_ids), bool)
    prediction = np.empty(len(item_ids), int)
    while not done.all():
        active = np.flatnonzero(~done)
        action = policy[state[active]]
        ending = action >= 4
        done[active[ending]] = True
        prediction[active[ending]] = action[ending] - 4
        remain = active[~ending]
        state[remain] = successors[state[remain], item_ids[remain], action[~ending]]
    costs = np.array([budget.spent(tuple(a for a, _ in h)) for h in sequences])[state]
    return np.column_stack((prediction == bank.y[item_ids], costs)), state


def experiment(output, seeds=10):
    bank = world(0.95, 0.65)
    budget = Budget()
    exact = fit(bank, budget).stats[0]
    histories, x, mask, successors = build(bank, budget)
    valid = np.random.default_rng(401).choice(len(bank.y), 1000, p=bank.w)
    test = np.arange(len(bank.y))
    rows = []
    for seed in range(seeds):
        pool = np.random.default_rng(seed + 1000).choice(len(bank.y), 4000, p=bank.w)
        online = weights(np.random.default_rng(seed + 73))
        target = [w.copy() for w in online]
        first, second = ([np.zeros_like(w) for w in online] for _ in range(2))
        q = np.zeros(mask.shape, dtype=np.float32)
        frozen_q = q.copy()
        log = sample_log(
            bank, mask, successors, pool, np.random.default_rng(seed + 2500), 5376
        )
        rng = np.random.default_rng(seed + 4500)
        choices = {}
        check = {192, 384, 576, 768, 1344, 2688, 4032, 5376}
        for t in range(1, 5377):
            ids = rng.integers(max(0, t - 128) * 64, 64 * t, size=128)
            state, action, reward, nxt, done = log[:, ids]
            end = done.astype(bool)
            ddqn = targets(online, target, x[nxt], mask[nxt], reward, end)
            update(online, first, second, x[state], action, ddqn, t)
            next_action = np.where(mask[nxt], q[nxt], -np.inf).argmax(1)
            tab_target = reward + (~end) * frozen_q[nxt, next_action]
            key = state * 6 + action
            counts = np.bincount(key, minlength=q.size)
            delta = np.bincount(
                key, weights=tab_target - q[state, action], minlength=q.size
            )
            q += (0.2 * delta / np.maximum(1, counts)).reshape(q.shape)
            if t % 50 == 0:
                target = [w.copy() for w in online]
                frozen_q = q.copy()
            if t in check:
                for method, policy in (
                    ("DDQN", greedy(online, x, mask)),
                    ("tabular-double-q", np.where(mask, q, -np.inf).argmax(1)),
                ):
                    stats = evaluate(
                        policy, bank, valid, histories, successors, budget
                    )[0].mean(0)
                    choices[method, t] = tuple(stats * [1, -1, -1]), policy
        for end, candidates in (
            (768, (192, 384, 576, 768)),
            (5376, (1344, 2688, 4032, 5376)),
        ):
            for method in ("DDQN", "tabular-double-q"):
                best = max(candidates, key=lambda t: choices[method, t][0])
                policy = choices[method, best][1]
                stats, state = evaluate(
                    policy, bank, test, histories, successors, budget
                )
                acc, c, m = bank.w @ stats
                class_mass = [
                    np.bincount(state, weights=bank.w * (bank.y == value))
                    for value in (0, 1)
                ]
                terminal = np.maximum(*class_mass).sum()
                assert acc <= terminal + 1e-9 and terminal <= exact + 1e-9
                rows.append(
                    {
                        "seed": seed,
                        "method": method,
                        "logged": 64 * end,
                        "replay_draws": 128 * end,
                        "checkpoint": best * 64,
                        "accuracy": acc,
                        "compute": c,
                        "communication": m,
                        "first": "DABC01"[policy[0]],
                        "terminal_oracle": terminal,
                        "routing_loss": exact - terminal,
                        "terminal_loss": max(0, terminal - acc),
                        "dp": exact,
                    }
                )
        print(f"seed {seed + 1}/{seeds}", flush=True)
    write(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    experiment(args.output)

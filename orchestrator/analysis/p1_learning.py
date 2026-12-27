"""Matched-log empirical planning and DDQN target/capacity ablations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np

from orchestrator.learning.ddqn import targets, update, weights, predict
from orchestrator.learning.matched import sample_log
from orchestrator.selection.core import interval, write
from . import CASES
from .attribution import STAGES, environment
from .theory import PARTS

METHODS = ("ddqn48", "expected48", "oracle-sampled48", "oracle-uniform48", "oracle-uniform128")
BINS = (0, 1, 10, 100, 1000)


def histogram(log, model):
    s, a, r, ns, end = log
    n = len(model.hist)
    key = 6 * s + a
    assert model.legal[s, a].all() and np.array_equal(end, a >= 4)
    assert (ns[~end.astype(bool)] > s[~end.astype(bool)]).all()
    counts = np.bincount(key, minlength=n * 6).reshape(n, 6)
    wins = np.bincount(key, weights=r, minlength=n * 6).reshape(n, 6)
    cont = a < 4
    successors = np.bincount(key[cont] * n + ns[cont], minlength=n * 6 * n).reshape(n, 6, n)
    assert np.array_equal(successors.sum(axis=2)[:, :4], counts[:, :4])
    assert (counts.sum() == log.shape[1]) and (wins[:, :4] == 0).all()
    return counts, wins, successors


def empirical(model, counts, wins, successors):
    """P(s'|s,a) from counted public transitions; unlogged calls stay unavailable."""
    q = np.full(counts.shape, -np.inf)
    values = np.zeros(len(q))
    for i in reversed(range(len(q))):
        total = counts[i, 4:].sum()
        if total:
            # Terminal reward and chosen binary label jointly reveal the golden
            # label. Pool both terminal actions without any extra observations.
            p = (wins[i, 5] + counts[i, 4] - wins[i, 4]) / total
        else:
            p = (wins[0, 5] + counts[0, 4] - wins[0, 4]) / max(1, counts[0, 4:].sum())
            for action, message in reversed(model.hist[i]):
                if action != 0:
                    p = message % 2
                    break
        q[i, 4:] = 1 - p, p
        actions = np.flatnonzero(counts[i, :4])
        q[i, actions] = successors[i, actions] @ values / counts[i, actions]
        values[i] = q[i].max()
    return q


def oracle_successors(model):
    n = len(model.hist)
    ids = np.zeros((n, 6, 6), dtype=int)
    probs = np.zeros_like(ids, dtype=np.float32)
    for i, rows in enumerate(model.rows):
        if not model.mass[i]:
            continue
        for a in np.flatnonzero(model.legal[i, :4]):
            nxt = model.next[i, rows, a]
            keys, reverse = np.unique(nxt, return_inverse=True)
            masses = np.bincount(reverse, weights=model.bank.w[rows]) / model.mass[i]
            assert len(keys) <= ids.shape[-1]
            ids[i, a, :len(keys)] = keys
            probs[i, a, :len(keys)] = masses
            assert abs(masses @ model.v[keys] - model.q[i, a]) < 1e-12
    return ids, probs


def init(seed, hidden):
    w = weights(np.random.default_rng(seed + 73))
    if hidden != 48:
        rng = np.random.default_rng(seed + 73)
        w = [rng.normal(0, .18, (w[0].shape[0], hidden)).astype("f"),
             np.zeros(hidden, "f"), rng.normal(0, .08, (hidden, 6)).astype("f"),
             np.zeros(6, "f")]
    return w, [p.copy() for p in w], [np.zeros_like(p) for p in w], [np.zeros_like(p) for p in w]


def train(task):
    case, seed = task
    model = environment(case)
    bank, x, legal = model.bank, model.x, model.legal
    valid = np.random.default_rng(401).choice(len(bank.y), 1000, p=bank.w)
    pool = np.random.default_rng(seed + 1000).choice(len(bank.y), 4000, p=bank.w)
    log = sample_log(bank, legal, model.next, pool, np.random.default_rng(seed + 2500),
                     STAGES[-1][-1])
    replay_rng = np.random.default_rng(seed + 4500)
    oracle_rng = np.random.default_rng(seed + 6300)
    support = legal & (model.mass[:, None] > 0)
    ss, aa = np.nonzero(support)
    nxt, prob = oracle_successors(model)
    learners = {method: init(seed, 128 if method.endswith("128") else 48) for method in METHODS}
    tab = np.zeros(legal.shape, dtype=np.float32)
    frozen_tab = tab.copy()
    result, coverage = [], []

    for stage in STAGES:
        best = {}
        start = 1 if stage == STAGES[0] else STAGES[0][-1] + 1
        for t in range(start, stage[-1] + 1):
            sample = replay_rng.integers(max(0, t - 128) * 64, t * 64, size=128)
            s, a, r, ns, end = log[:, sample]
            done = end.astype(bool)
            ix = oracle_rng.integers(len(ss), size=len(s))
            os, oa = ss[ix], aa[ix]
            for method, (w, target, m, v) in learners.items():
                if method == "ddqn48":
                    tr, ac = s, a
                    y = targets(w, target, x[ns], legal[ns], r, done)
                elif method == "expected48":
                    tr, ac = s, a
                    greedy = np.where(legal, predict(w, x), -np.inf).argmax(axis=1)
                    tv = np.take_along_axis(predict(target, x), greedy[:, None], axis=1)[:, 0]
                    y = (tv[nxt[s, a]] * prob[s, a]).sum(axis=1)
                    y[done] = model.q[s[done], a[done]]
                else:
                    tr, ac = (s, a) if method == "oracle-sampled48" else (os, oa)
                    y = model.q[tr, ac].astype("f")
                update(w, m, v, x[tr], ac, y, t)
                if t % 50 == 0 and method in ("ddqn48", "expected48"):
                    for dst, src in zip(target, w, strict=True):
                        dst[:] = src
            next_action = np.where(legal[ns], tab[ns], -np.inf).argmax(1)
            tab_y = r + (~done) * frozen_tab[ns, next_action]
            keys = s * 6 + a
            n = np.bincount(keys, minlength=tab.size)
            err = np.bincount(keys, weights=tab_y - tab[s, a], minlength=tab.size)
            tab += (0.2 * err / np.maximum(n, 1)).reshape(tab.shape)
            if t % 50 == 0:
                frozen_tab[:] = tab
            if t not in stage:
                continue
            counts, wins, succ = histogram(log[:, :t * 64], model)
            estimates = {k: predict(learner[0], x) for k, learner in learners.items()}
            estimates["tabular-double-q"] = tab.copy()
            estimates["empirical-dp"] = empirical(model, counts, wins, succ)
            for method, q in estimates.items():
                policy = np.where(legal, q, -np.inf).argmax(1)
                score = tuple(model.value(policy, valid).mean(0) * [1, -1, -1])
                if method not in best or score > best[method][0]:
                    best[method] = score, policy, q, counts, t

        for method, (val, policy, q, counts, t) in best.items():
            stats, nodes = model.losses(policy)
            labels = ["".join("DABC"[a] + str(v) for a, v in h) or "-" for h in model.hist]
            seen = {node["history"]: node for node in nodes}
            path = np.array([i for i, label in enumerate(labels) if label in seen])
            chosen = policy[path]
            gaps = model.v[path] - model.q[path, chosen]
            regret = model.mass[path] * gaps
            assert abs(regret.sum() - stats["loss"]) < 1e-12
            allowed = support & np.isfinite(q)
            err = np.zeros_like(model.q)
            err[allowed] = (q[allowed] - model.q[allowed]) ** 2
            key = dict(case=case, seed=seed, logged=stage[-1] * 64, method=method)
            forced = policy.copy()
            forced[0] = int(model.q[0].argmax())
            root_stats, _ = model.losses(forced)
            result.append(dict(**key, checkpoint=t * 64, valid_accuracy=val[0],
                               first="DABC01"[policy[0]], **stats,
                               q_rmse=float(np.sqrt(err[allowed].mean())),
                               root_oracle_accuracy=root_stats["accuracy"],
                               covered_pairs=int((support & (counts > 0)).sum()),
                               reachable_pairs=int(support.sum())))
            for j, lower in enumerate(BINS):
                upper = BINS[j + 1] if j < len(BINS) - 1 else np.iinfo(np.int64).max
                in_bin = (counts >= lower) & (counts < upper)
                selected = in_bin[path, chosen]
                evaluated = in_bin & allowed
                coverage.append(dict(**key, lower=lower, upper=upper if j < len(BINS)-1 else "",
                                     pairs=int((in_bin & support).sum()),
                                     estimated=int(evaluated.sum()),
                                     q_rmse=float(np.sqrt(err[evaluated].mean())) if evaluated.any() else "",
                                     on_policy_histories=int(selected.sum()),
                                     occupancy_mass=model.mass[path[selected]].sum(),
                                     regret=regret[selected].sum()))
    return result, coverage


def run(out, cases, seeds, workers):
    tasks = [(case, seed) for case in cases for seed in range(seeds)]
    start = perf_counter()
    rows, coverage = train(tasks[0])
    print(f"First matched P1 seed: {perf_counter()-start:.2f}s", flush=True)
    with ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as ex:
        for i, (result, per_bin) in enumerate(ex.map(train, tasks[1:]) if ex else
                                               map(train, tasks[1:]), 2):
            rows.extend(result)
            coverage.extend(per_bin)
            if i % 5 == 0:
                print(f"{i}/{len(tasks)} matched seeds", flush=True)
    summary, paired = [], []
    for case in cases:
        for stage in STAGES:
            logged = stage[-1] * 64
            group = [r for r in rows if (r["case"], r["logged"]) == (case, logged)]
            base = {r["seed"]: r for r in group if r["method"] == "ddqn48"}
            for method in dict.fromkeys(r["method"] for r in group):
                match = [r for r in group if r["method"] == method]
                key = dict(case=case, logged=logged, method=method, n=len(match))
                fields = ("accuracy", "optimum", "loss", "compute", "communication",
                          "q_rmse", "root_oracle_accuracy", "covered_pairs", *PARTS)
                summary.append(dict(**key, **{f: np.mean([r[f] for r in match]) for f in fields}))
                for field in ("accuracy",):
                    diff = np.array([r[field] - base[r["seed"]][field] for r in match])
                    delta, lo, hi = interval(diff)
                    paired.append(dict(**key, metric=field, delta=delta, lo=lo, hi=hi))
    write(out / "learning-seeds.csv", rows)
    write(out / "learning-summary.csv", summary)
    write(out / "learning-coverage.csv", coverage)
    write(out / "learning-paired.csv", paired)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cases", nargs="+", choices=tuple(CASES), default=list(CASES))
    cli.add_argument("--seeds", type=int, default=10)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    if min(args.seeds, args.workers) < 1:
        cli.error("need positive seeds and workers")
    run(args.out, args.cases, args.seeds, args.workers)

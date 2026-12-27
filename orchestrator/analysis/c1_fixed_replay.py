"""C1 pilot: cross fixed behavior-log size with the DDQN update budget."""

import argparse
import csv
import gzip
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from os import environ
from pathlib import Path
from time import perf_counter

import numpy as np

from orchestrator import RESULTS
from orchestrator.learning.ddqn import greedy, update
from orchestrator.learning.matched import sample_log
from orchestrator.selection.core import write

from . import CASES
from .attribution import environment
from .p1_learning import empirical, histogram, init, oracle_successors
from .r2_learning import PROTOCOLS, Observed, full_target
from .r2_learning import train as streaming_train
from .theory import PARTS

SIZES = (49_152, 344_064)
BUDGETS = (768, 5376)
METHODS = (
    "ddqn48",
    "empirical-terminal",
    "true-terminal",
    "true-transition",
    "expected48",
)
DP = "empirical-dp"
THREAD_ENV = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)
METRICS = ("accuracy", "optimum", "loss", "compute", "communication", *PARTS)


def array_digest(array):
    return sha256(np.asarray(array, dtype="<i4", order="C")).hexdigest()


def fixed_training(model, seed, log, budgets, observed, oracle):
    """No finite schedule or checkpoint selection; the short run is an exact prefix."""
    n = len(model.x)
    rng = np.random.default_rng(seed + 4500)
    draws = rng.integers(log.shape[1], size=(max(budgets), 128))
    learners = {name: init(seed, 48) for name in METHODS}
    update_counts = np.zeros(n * 6, np.int64)
    log_pairs = 6 * log[0] + log[1]
    for t, ids in enumerate(draws, 1):
        batch = log[:, ids]
        s, a = batch[:2]
        update_counts += np.bincount(log_pairs[ids], minlength=n * 6)
        for name, (w, target, m, v) in learners.items():
            y = full_target(w, target, model, batch, observed, oracle, PROTOCOLS[name])
            update(w, m, v, model.x[s], a, y, t)
            if t % 50 == 0:
                for dst, src in zip(target, w, strict=True):
                    dst[:] = src
        if t in budgets:
            policies = {
                name: greedy(w, model.x, model.legal)
                for name, (w, *_) in learners.items()
            }
            yield t, policies, update_counts.reshape(n, 6).copy(), draws[:t]


def train(task):
    case, seed, sizes, budgets, pool_size, pool_offset = task
    start = perf_counter()
    model = environment(case)
    bank = model.bank
    support = model.legal & (model.mass[:, None] > 0)
    pool = np.random.default_rng(seed + 1000 + pool_offset).choice(
        len(bank.y), pool_size, p=bank.w
    )
    full_log = sample_log(
        bank,
        model.legal,
        model.next,
        pool,
        np.random.default_rng(seed + 2500),
        max(sizes) // 64,
    )
    oracle = oracle_successors(model)
    rows, branches, coverage = [], [], []
    for size in sizes:
        log = full_log[:, :size]
        counts, wins, successors = histogram(log, model)
        observed = Observed(len(model.x))
        observed.add(log)
        np.testing.assert_array_equal(observed.count, counts)
        assert not counts[~support].any()
        dp_policy = empirical(model, counts, wins, successors).argmax(axis=1)
        log_digest = array_digest(log)
        for t, policies, updates, draws in fixed_training(
            model, seed, log, budgets, observed, oracle
        ):
            assert updates.sum() == t * 128
            assert not updates[counts == 0].any()
            key = {
                "case": case,
                "seed": seed,
                "pool_size": pool_size,
                "logged": size,
                "update_budget": t,
            }
            coverage.append(
                dict(
                    **key,
                    pool_digest=array_digest(pool),
                    log_digest=log_digest,
                    replay_digest=array_digest(draws),
                    log_counts=counts[support].tolist(),
                    update_counts=updates[support].tolist(),
                )
            )
            for name, policy in {**policies, DP: dp_policy}.items():
                stats, nodes = model.losses(policy)
                row_key = dict(**key, method=name)
                rows.append(
                    dict(
                        **row_key,
                        updates=0 if name == DP else t,
                        replay_draws=0 if name == DP else t * 128,
                        first="DABC01"[policy[0]],
                        **stats,
                        logged_pairs=int(np.count_nonzero(counts)),
                        updated_pairs=0
                        if name == DP
                        else int(np.count_nonzero(updates)),
                        reachable_pairs=int(support.sum()),
                        policy="".join(map(str, policy)),
                    )
                )
                visited = {node["history"] for node in nodes}
                for i, h in enumerate(model.hist):
                    history = "".join("DABC"[a] + str(m) for a, m in h) or "-"
                    if not model.mass[i] or (
                        history not in visited and tuple(a for a, _ in h) != (0, 1)
                    ):
                        continue
                    a = policy[i]
                    gap = model.v[i] - model.q[i, a]
                    branches.append(
                        dict(
                            **row_key,
                            history=history,
                            on_policy=history in visited,
                            mass=model.mass[i],
                            action="DABC01"[a],
                            optimal_actions="".join(
                                "DABC01"[j]
                                for j in np.flatnonzero(
                                    np.isclose(
                                        model.q[i], model.v[i], atol=1e-12, rtol=0
                                    )
                                )
                            ),
                            gap=gap,
                            regret=model.mass[i] * gap if history in visited else 0,
                            log_count=int(counts[i, a]),
                            update_count=0 if name == DP else int(updates[i, a]),
                        )
                    )
    return rows, branches, coverage, perf_counter() - start


def aggregate(rows):
    grouped = {}
    paired = []
    for r in rows:
        key = tuple(r[k] for k in ("case", "pool_size", "logged", "update_budget"))
        grouped.setdefault(key, {}).setdefault(r["method"], {})[r["seed"]] = r
    summary = []
    for key, group in grouped.items():
        cell = dict(
            zip(("case", "pool_size", "logged", "update_budget"), key, strict=True)
        )
        baseline = group["ddqn48"]
        for method, by_seed in group.items():
            match = list(by_seed.values())
            summary.append(
                dict(
                    **cell,
                    method=method,
                    n=len(match),
                    optimal_seeds=sum(abs(r["loss"]) < 1e-12 for r in match),
                    **{m: np.mean([r[m] for r in match]) for m in METRICS},
                )
            )
        comparisons = {
            f"{method}-ddqn48": {
                s: r["accuracy"] - baseline[s]["accuracy"] for s, r in by_seed.items()
            }
            for method, by_seed in group.items()
            if method != "ddqn48"
        }
        comparisons["true-terminal-true-transition"] = {
            s: group["true-terminal"][s]["accuracy"]
            - group["true-transition"][s]["accuracy"]
            for s in baseline
        }
        comparisons["true-factorial-interaction"] = {
            s: group["expected48"][s]["accuracy"]
            + baseline[s]["accuracy"]
            - group["true-terminal"][s]["accuracy"]
            - group["true-transition"][s]["accuracy"]
            for s in baseline
        }
        for contrast, deltas in comparisons.items():
            for seed, delta in deltas.items():
                paired.append(
                    dict(**cell, contrast=contrast, seed=seed, accuracy_delta=delta)
                )
    return summary, paired


def anchors(seeds):
    baseline = RESULTS / "review2" / "reward-seeds.csv"
    with baseline.open(newline="") as handle:
        frozen = {
            (r["case"], int(r["seed"]), int(r["logged"]), r["method"]): r
            for r in csv.DictReader(handle)
        }
    rows = []
    for case, seed in seeds:
        replayed, _, _ = streaming_train(case, seed)
        for r in replayed:
            key = r["case"], r["seed"], r["logged"], r["method"]
            ref = frozen[key]
            policy_match = r["policy"] == ref["policy"]
            checkpoint_match = r["checkpoint"] == int(ref["checkpoint"])
            metric_match = all(abs(r[m] - float(ref[m])) < 1e-12 for m in METRICS)
            assert policy_match and checkpoint_match and metric_match, key
            rows.append(
                dict(
                    **r,
                    archive_policy_match=policy_match,
                    archive_checkpoint_match=checkpoint_match,
                    archive_metric_match=metric_match,
                )
            )
    return rows


def run(out, cases, seeds, sizes, budgets, workers, pool_size, pool_offset, anchor):
    out.mkdir(parents=True)
    start = perf_counter()
    tasks = [
        (case, seed, sizes, budgets, pool_size, pool_offset)
        for case in cases
        for seed in seeds
    ]
    rows, branches, coverage, timing = [], [], [], []
    with (
        ProcessPoolExecutor(max_workers=workers)
        if workers > 1
        else nullcontext() as executor
    ):
        dispatch = executor.map if executor else map
        for task, (r, b, c, seconds) in zip(tasks, dispatch(train, tasks), strict=True):
            rows.extend(r)
            branches.extend(b)
            coverage.extend(c)
            timing.append({"case": task[0], "seed": task[1], "wall_seconds": seconds})
            print(f"{task[0]} seed {task[1]}: {seconds:.2f}s", flush=True)
    summary, paired = aggregate(rows)
    write(out / "seeds.csv", rows)
    write(out / "summary.csv", summary)
    write(out / "paired.csv", paired)
    write(out / "branches.csv", branches)
    write(out / "timing.csv", timing)
    layouts = {
        case: np.argwhere(model.legal & (model.mass[:, None] > 0)).tolist()
        for case in cases
        for model in (environment(case),)
    }
    payload = json.dumps(
        {"layouts": layouts, "snapshots": coverage}, separators=(",", ":")
    )
    (out / "coverage.json.gz").write_bytes(gzip.compress(payload.encode(), mtime=0))
    anchor_source = RESULTS / "review2" / "reward-seeds.csv"
    anchor_wall_seconds = None
    if anchor:
        anchor_started = perf_counter()
        write(out / "streaming-anchor.csv", anchors([(cases[0], seeds[0])]))
        anchor_wall_seconds = perf_counter() - anchor_started
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "pilot": True,
                "cases": cases,
                "seeds": seeds,
                "sizes": sizes,
                "update_budgets": budgets,
                "pool_size": pool_size,
                "pool_seed_offset": 1000 + pool_offset,
                "behavior_seed_offset": 2500,
                "replay_seed_offset": 4500,
                "init_seed_offset": 73,
                "behavior_batch": 64,
                "replay_batch": 128,
                "target_sync": 50,
                "workers": workers,
                "replay": "uniform with replacement over complete fixed log",
                "selection": "fixed endpoint",
                "dp": "P1 empirical DP; no gradient updates; repeated per budget",
                "anchor_method": "original r2_learning.train" if anchor else None,
                "anchor_archive": str(anchor_source) if anchor else None,
                "anchor_archive_sha256": sha256(anchor_source.read_bytes()).hexdigest()
                if anchor
                else None,
                "anchor_wall_seconds": anchor_wall_seconds,
                "wall_seconds": perf_counter() - start,
                "python": platform.python_version(),
                "numpy": np.__version__,
                "blas_threads": {k: environ.get(k) for k in THREAD_ENV},
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cases", nargs="+", choices=tuple(CASES), default=list(CASES))
    cli.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    cli.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    cli.add_argument("--updates", nargs="+", type=int, default=list(BUDGETS))
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    cli.add_argument("--pool-size", type=int, default=4000)
    cli.add_argument("--pool-offset", type=int, default=0)
    cli.add_argument("--anchor", action="store_true")
    args = cli.parse_args()
    if args.out.exists():
        cli.error("output already exists")
    if any(n < 64 or n % 64 for n in args.sizes) or min(args.updates) < 1:
        cli.error(
            "log sizes must be positive multiples of 64 and update budgets must be positive"
        )
    if any(
        len(set(v)) != len(v)
        for v in (args.cases, args.seeds, args.sizes, args.updates)
    ):
        cli.error("cases, seeds, sizes and budgets must be distinct within each list")
    if min(args.seeds) < 0 or args.pool_offset < 0 or args.pool_size < 1:
        cli.error("pool size must be positive and seeds and pool offset nonnegative")
    if args.anchor and args.seeds[0] not in range(10):
        cli.error("first anchor seed must be in the original review2 archive (0–9)")
    run(
        args.out,
        args.cases,
        args.seeds,
        sorted(args.sizes),
        sorted(args.updates),
        args.workers,
        args.pool_size,
        args.pool_offset,
        args.anchor,
    )

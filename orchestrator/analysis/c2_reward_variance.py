"""C2 pilot: vary only terminal reward noise using a simulator-only oracle mean."""

import argparse
import csv
import gzip
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from os import environ
from pathlib import Path
from time import perf_counter

import numpy as np

from orchestrator import ROOT
from orchestrator.learning.ddqn import greedy, targets, update
from orchestrator.learning.matched import sample_log
from orchestrator.selection.core import write

from . import CASES
from .attribution import environment
from .c1_fixed_replay import BUDGETS, METRICS, SIZES, THREAD_ENV, array_digest
from .p1_learning import init

ALPHAS = (0.0, 0.5, 1.0)
SEEDS = (0, 1, 2)
POOL_SIZE = 4000
LOG_SIZE = max(SIZES)
REFERENCE = ROOT / "runs" / "two-week-c1-fixed-pilot"
FIELDS = (*METRICS, "root_loss", "branch_loss")


def dose(reward, mean, alpha):
    if alpha == 1:
        return reward
    return (1 - alpha) * mean + alpha * reward


def training_target(w, target, model, batch, alpha):
    s, a, r, nxt, end = batch
    done = end.astype(bool)
    y = targets(w, target, model.x[nxt], model.legal[nxt], r, done)
    if alpha != 1:
        y[done] = dose(r[done], model.q[s[done], a[done]], alpha)
    return y


def moment_audit(model, log, alpha):
    # Under the simulator, R|s,a is Bernoulli(mu); on the fixed log its
    # conditional mean is instead p_hat, which need not equal mu.
    s, a, r, _, end = log
    terminal = end.astype(bool)
    key = len(model.x) * (a[terminal] - 4) + s[terminal]
    total = np.bincount(key, minlength=2 * len(model.x))
    wins = np.bincount(key, weights=r[terminal], minlength=len(total))
    supported = np.tile(model.mass > 0, 2)
    logged = total > 0
    assert not logged[~supported].any()
    mu = model.q[:, 4:].T.ravel()
    group = mu[supported]
    rows_s, rows_a = np.unravel_index(np.flatnonzero(supported), (2, len(model.x)))[::-1]
    p = np.array([
        np.sum(model.bank.w[ids] * (model.bank.y[ids] == a))
        / model.mass[s]
        for s, a in zip(rows_s, rows_a, strict=True)
        for ids in (model.rows[s],)
    ])
    lo, hi = dose(0, group, alpha), dose(1, group, alpha)
    mean = (1 - p) * lo + p * hi
    variance = (1 - p) * (lo - mean) ** 2 + p * (hi - mean) ** 2
    mean_error = np.max(np.abs(mean - group))
    variance_error = np.max(np.abs(variance - alpha**2 * group * (1 - group)))

    empirical_p = wins[logged] / total[logged]
    raw = dose(r[terminal], mu[key], alpha)
    sums = np.bincount(key, weights=raw, minlength=len(total))
    empirical_mean = sums[logged] / total[logged]
    conditional_mean = np.zeros_like(sums)
    conditional_mean[logged] = empirical_mean
    squares = np.bincount(
        key, weights=(raw - conditional_mean[key]) ** 2, minlength=len(total)
    )
    empirical_variance = squares[logged] / total[logged]
    empirical_mean_error = np.max(
        np.abs(empirical_mean - dose(empirical_p, mu[logged], alpha))
    )
    empirical_variance_error = np.max(
        np.abs(empirical_variance - alpha**2 * empirical_p * (1 - empirical_p))
    )
    assert max(mean_error, variance_error, empirical_mean_error, empirical_variance_error) < 1e-9
    return dict(
        alpha=alpha,
        simulator_terminal_pairs=int(supported.sum()),
        log_terminal_pairs=int(logged.sum()),
        simulator_max_mean_error=mean_error,
        simulator_max_variance_error=variance_error,
        log_max_mean_formula_error=empirical_mean_error,
        log_max_variance_formula_error=empirical_variance_error,
        log_replay_weighted_conditional_variance=squares.sum() / terminal.sum(),
        log_replay_weighted_abs_mean_shift_from_sample=np.average(
            np.abs(empirical_mean - empirical_p), weights=total[logged]
        ),
    )


def train(task):
    case, seed = task
    start = perf_counter()
    model = environment(case)
    bank = model.bank
    pool = np.random.default_rng(seed + 1000).choice(len(bank.y), POOL_SIZE, p=bank.w)
    log = sample_log(
        bank, model.legal, model.next, pool, np.random.default_rng(seed + 2500),
        LOG_SIZE // 64,
    )
    support = model.legal & (model.mass[:, None] > 0)
    assert support[log[0], log[1]].all()
    assert np.array_equal(log[4], log[1] >= 4)
    draws = np.random.default_rng(seed + 4500).integers(LOG_SIZE, size=(max(BUDGETS), 128))
    learners = {alpha: init(seed, 48) for alpha in ALPHAS}
    key = dict(case=case, seed=seed, logged=LOG_SIZE)
    moments = [dict(**key, **moment_audit(model, log, alpha)) for alpha in ALPHAS]
    coverage_key = dict(**key, pool_digest=array_digest(pool), log_digest=array_digest(log))
    rows, branches, coverage = [], [], []
    for t, ids in enumerate(draws, 1):
        batch = log[:, ids]
        s, a = batch[:2]
        if t in BUDGETS:
            coverage.append(dict(**coverage_key, update_budget=t, replay_digest=array_digest(draws[:t])))
        for alpha, (w, target, m, v) in learners.items():
            y = training_target(w, target, model, batch, alpha)
            update(w, m, v, model.x[s], a, y, t)
            if t % 50 == 0:
                for dst, src in zip(target, w, strict=True):
                    dst[:] = src
            if t not in BUDGETS:
                continue
            policy = greedy(w, model.x, model.legal)
            stats, nodes = model.losses(policy)
            visited = {node["history"] for node in nodes}
            row_key = dict(**key, update_budget=t, alpha=alpha)
            regrets = {}
            for i, h in enumerate(model.hist):
                history = "".join("DABC"[j] + str(msg) for j, msg in h) or "-"
                on_policy = history in visited
                if not model.mass[i] or (not on_policy and tuple(j for j, _ in h) != (0, 1)):
                    continue
                action = policy[i]
                gap = model.v[i] - model.q[i, action]
                regret = model.mass[i] * gap if on_policy else 0.0
                regrets[history] = regret
                branches.append(dict(
                    **row_key, history=history, on_policy=on_policy, mass=model.mass[i],
                    action="DABC01"[action], gap=gap, regret=regret,
                ))
            root = regrets.pop("-")
            branch = sum(regrets.values())
            np.testing.assert_allclose(root + branch, stats["loss"], atol=1e-12, rtol=0)
            rows.append(dict(
                **row_key, first="DABC01"[policy[0]], **stats, root_loss=root,
                branch_loss=branch, policy="".join(map(str, policy)),
            ))
    return rows, branches, moments, coverage, perf_counter() - start


def cross_check(reference, rows, coverage):
    def key(row):
        return row["case"], int(row["seed"]), int(row["logged"]), int(row["update_budget"])

    archived = json.loads(gzip.decompress((reference / "coverage.json.gz").read_bytes()))
    by_cell = {key(r): r for r in archived["snapshots"]}
    audit = []
    for row in coverage:
        baseline = by_cell[key(row)]
        digests = {k: row[k] == baseline[k] for k in ("pool_digest", "log_digest", "replay_digest")}
        assert all(digests.values()), key(row)
    with (reference / "seeds.csv").open(newline="") as handle:
        policies = {(key(r), r["method"]): r for r in csv.DictReader(handle)}
    for row in rows:
        if row["alpha"] not in (0, 1):
            continue
        method = "ddqn48" if row["alpha"] == 1 else "true-terminal"
        ref = policies[key(row), method]
        same_policy = row["policy"] == ref["policy"]
        same_metrics = all(abs(row[m] - float(ref[m])) < 1e-12 for m in METRICS)
        assert same_policy and same_metrics, (key(row), method)
        audit.append(dict(
            case=row["case"], seed=row["seed"], logged=row["logged"],
            update_budget=row["update_budget"], alpha=row["alpha"], c1_method=method,
            identical_policy=same_policy, exact_metrics_within_1e_12=same_metrics,
        ))
    return audit


def summarize(rows):
    by_cell = {}
    for row in rows:
        key = row["case"], row["update_budget"]
        by_cell.setdefault(key, {}).setdefault(row["alpha"], {})[row["seed"]] = row
    summary, paired = [], []
    for (case, t), group in by_cell.items():
        baseline = group[1.0]
        for alpha, seeds in group.items():
            summary.append(dict(
                case=case, update_budget=t, alpha=alpha, n=len(seeds),
                optimal_seeds=sum(abs(r["loss"]) < 1e-12 for r in seeds.values()),
                start_D=sum(r["first"] == "D" for r in seeds.values()),
                **{f: np.mean([r[f] for r in seeds.values()]) for f in FIELDS},
            ))
            if alpha != 1:
                paired.extend(dict(
                    case=case, update_budget=t, alpha=alpha, seed=s,
                    **{f"{f}_delta": r[f] - baseline[s][f] for f in FIELDS},
                ) for s, r in seeds.items())
    return summary, paired


def run(out, workers, reference):
    start = perf_counter()
    tasks = [(case, seed) for case in CASES for seed in SEEDS]
    rows, branches, moments, coverage, timing = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as executor:
        dispatch = executor.map if executor else map
        for (case, seed), (r, b, m, c, seconds) in zip(tasks, dispatch(train, tasks), strict=True):
            rows.extend(r)
            branches.extend(b)
            moments.extend(m)
            coverage.extend(c)
            timing.append(dict(case=case, seed=seed, wall_seconds=seconds))
            print(f"{case} seed {seed}: {seconds:.2f}s", flush=True)
    audit = cross_check(reference, rows, coverage)
    summary, paired = summarize(rows)
    out.mkdir(parents=True)
    for name, records in (
        ("seeds", rows), ("branches", branches), ("moments", moments),
        ("coverage", coverage), ("timing", timing), ("c1-cross-check", audit),
        ("summary", summary), ("paired", paired),
    ):
        write(out / f"{name}.csv", records)
    (out / "manifest.json").write_text(json.dumps(dict(
        pilot=True, cases=list(CASES), seeds=SEEDS, alphas=ALPHAS, log_size=LOG_SIZE,
        updates=BUDGETS, pool_size=POOL_SIZE, pool_seed_offset=1000, behavior_seed_offset=2500,
        replay_seed_offset=4500, init_seed_offset=73, workers=workers,
        behavior_batch=64, replay_batch=128, target_sync=50,
        c1_reference=str(reference), c1_matching_digest_snapshots=len(coverage),
        replay="uniform with replacement over complete fixed log",
        selection="fixed checkpoints in one update stream; no selection",
        continuation="ordinary sampled Double DQN at all doses",
        terminal_mean="true simulator conditional reward; not deployable",
        terminal_target="mu + alpha*(reward - mu), with original reward passed through at alpha=1",
        part_definition="root and non-root sums of exact on-policy occupancy-weighted Bellman gaps",
        trajectory_folded_empirical="not implemented",
        python=platform.python_version(), numpy=np.__version__,
        blas_threads={k: environ.get(k) for k in THREAD_ENV},
        wall_seconds=perf_counter() - start,
    ), indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=(1, 2), default=2)
    cli.add_argument("--reference", type=Path, default=REFERENCE)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("output already exists")
    if any(environ.get(k) != "1" for k in THREAD_ENV):
        cli.error("set all BLAS thread limits to 1: " + ", ".join(THREAD_ENV))
    run(args.out, args.workers, args.reference)

"""Pre-specified C2 dose replication on seeds disjoint from the C2 pilot."""

import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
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
from .c2_reward_variance import (
    BUDGETS, LOG_SIZE, METRICS, POOL_SIZE, THREAD_ENV, array_digest, init, moment_audit,
)

SEEDS = tuple(range(3, 27))
DOSES = (0.0, 0.25, 0.5, 1.0)
CONTROLS = ("true", "block")
ARMS = tuple((c, a) for c in CONTROLS for a in DOSES[:-1]) + (("raw", 1.0),)
REFERENCE = ROOT / "runs/two-week-c1-fixed-main-24"
TOL = 1e-12


def block_responses(s, a, r, done, n):
    k = 2 * s[done] + a[done] - 4
    count = np.bincount(k, minlength=2 * n)[k]
    wins = np.bincount(k, weights=r[done], minlength=2 * n).astype(np.int64)[k]
    return {q / 4: ((4 - q) * wins + q * count * r[done]) / (4 * count)
            for q in (0, 1, 2)}


def check_block(s, a, r, done, responses):
    terminal = r[done]
    _, groups, count = np.unique(np.column_stack((s[done], a[done])), axis=0,
                                return_inverse=True, return_counts=True)
    raw_mean = np.bincount(groups, weights=terminal) / count
    raw_resid = terminal - raw_mean[groups]
    raw_var = np.bincount(groups, weights=raw_resid**2) / count
    result = []
    for alpha, response in (*responses.items(), (1.0, terminal)):
        mean = np.bincount(groups, weights=response) / count
        var = np.bincount(groups, weights=(response - mean[groups])**2) / count
        mean_error = np.max(abs(mean - raw_mean))
        variance_error = np.max(abs(var - alpha**2 * raw_var))
        if max(mean_error, variance_error) > TOL:
            raise ValueError("Realized conditional mean or variance does not match")
        result.append(dict(alpha=alpha, terminal_occurrences=len(terminal),
                           terminal_pairs=len(count), max_mean_error=mean_error,
                           max_variance_error=variance_error,
                           weighted_variance=np.average(var, weights=count)))
    return result


def train(task):
    case, seed = task
    start = perf_counter()
    model = environment(case)
    x, legal, bank = model.x, model.legal, model.bank
    pool = np.random.default_rng(seed + 1000).choice(len(bank.y), POOL_SIZE, p=bank.w)
    log = sample_log(bank, legal, model.next, pool, np.random.default_rng(seed + 2500),
                     LOG_SIZE // 64)
    assert (legal & (model.mass[:, None] > 0))[log[0], log[1]].all()
    assert np.array_equal(log[4], log[1] >= 4)
    draws = np.random.default_rng(seed + 4500).integers(LOG_SIZE, size=(BUDGETS[-1], 128))
    learners = {arm: init(seed, 48) for arm in ARMS}
    common = dict(case=case, seed=seed, logged=LOG_SIZE)
    moments = [{**common, **moment_audit(model, log, alpha)} for alpha in DOSES]
    rows, coverage, audit = [], [], []
    for lo, hi in zip((0, *BUDGETS[:-1]), BUDGETS, strict=True):
        block = draws[lo:hi]
        states, actions, rewards, _, end = log[:, block]
        done = end.astype(bool)
        responses = block_responses(states, actions, rewards, done, len(x))
        audit.extend({**common, "first_update": lo + 1, "last_update": hi, **row}
                     for row in check_block(states, actions, rewards, done, responses))
        coverage.append(dict(**common, update_budget=hi, pool_digest=array_digest(pool),
                             log_digest=array_digest(log), replay_digest=array_digest(draws[:hi]),
                             block_digest=array_digest(block)))
        block_y = {}
        for alpha, response in responses.items():
            block_y[alpha] = rewards.astype(float)
            block_y[alpha][done] = response
        for i, ix in enumerate(block):
            t = lo + i + 1
            s, a, r, nxt, end = log[:, ix]
            terminal = end.astype(bool)
            mu = model.q[s[terminal], a[terminal]]
            for (control, alpha), (w, target, m, v) in learners.items():
                y = targets(w, target, x[nxt], legal[nxt], r, terminal)
                if control == "true":
                    y[terminal] = (1 - alpha) * mu + alpha * r[terminal]
                elif control == "block":
                    y[terminal] = block_y[alpha][i, terminal]
                update(w, m, v, x[s], a, y, t)
                if t % 50 == 0:
                    for dst, src in zip(target, w, strict=True):
                        dst[:] = src
                if t == hi:
                    policy = greedy(w, x, legal)
                    stats, _ = model.losses(policy)
                    root = model.mass[0] * (model.v[0] - model.q[0, policy[0]])
                    rows.append(dict(**common, update_budget=hi, control=control, alpha=alpha,
                                     **stats, root_loss=root, branch_loss=stats["loss"] - root,
                                     policy="".join(map(str, policy))))
    print(f"{case} seed {seed}: {perf_counter() - start:.2f}s", flush=True)
    return rows, coverage, audit, moments


def verify_reference(reference, rows, coverage):
    def key(r):
        return r["case"], int(r["seed"]), int(r["logged"]), int(r["update_budget"])

    snapshots = json.loads(gzip.decompress((reference / "coverage.json.gz").read_bytes()))
    ref = {key(r): r for r in snapshots["snapshots"]}
    for row in coverage:
        archived = ref[key(row)]
        if any(row[k] != archived[k] for k in ("pool_digest", "log_digest", "replay_digest")):
            raise ValueError(f"C1 stream mismatch: {key(row)}")
    with (reference / "seeds.csv").open(newline="") as stream:
        ref = {(key(r), r["method"]): r for r in csv.DictReader(stream)}
    verified = []
    for r in rows:
        method = {("true", 0.0): "true-terminal", ("raw", 1.0): "ddqn48"}.get(
            (r["control"], r["alpha"]))
        if method:
            archived = ref[key(r), method]
            if r["policy"] != archived["policy"] or any(
                abs(r[m] - float(archived[m])) > TOL for m in METRICS
            ):
                raise ValueError(f"C1 endpoint mismatch: {key(r)} / {method}")
            verified.append({k: r[k] for k in ("case", "seed", "update_budget", "control",
                                                "alpha", "policy")})
    return verified


def summarize(rows, cases, seeds):
    cells = {(r["case"], r["seed"], r["update_budget"], r["control"], r["alpha"]): r
             for r in rows}
    draws = np.random.default_rng(25226).integers(len(seeds), size=(20_000, len(seeds)))

    def get(case, seed, t, control, dose):
        return cells[case, seed, t, "raw" if dose == 1 else control, dose]

    paired, summary = [], []
    contrasts = [(a, 1.0) for a in DOSES[:-1]] + list(zip(DOSES[:2], DOSES[1:3]))
    for t in BUDGETS:
        for control in CONTROLS:
            for a, b in contrasts:
                by_case = []
                for case in cases:
                    deltas = []
                    for seed in seeds:
                        r, base = (get(case, seed, t, control, d) for d in (a, b))
                        delta = r["loss"] - base["loss"]
                        deltas.append(delta)
                        paired.append(dict(case=case, seed=seed, update_budget=t, control=control,
                                           alpha=a, against=b, loss_delta=delta,
                                           root_loss_delta=r["root_loss"] - base["root_loss"],
                                           branch_loss_delta=r["branch_loss"] - base["branch_loss"]))
                    by_case.append(deltas)
                groups = [(case, np.array(d)) for case, d in zip(cases, by_case, strict=True)]
                groups.append(("case-average", np.mean(by_case, axis=0)))
                for case, values in groups:
                    lo, hi = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
                    summary.append(dict(case=case, update_budget=t, control=control, alpha=a,
                                        against=b, primary=t == BUDGETS[-1] and a == 0 and b == 1
                                        and case == "case-average", seeds=len(seeds),
                                        loss_delta=values.mean(), low=lo, high=hi,
                                        improved=int((values < -TOL).sum()),
                                        worsened=int((values > TOL).sum()),
                                        unchanged=int((abs(values) <= TOL).sum())))
    return paired, summary


def run(out, workers, reference, smoke):
    start = perf_counter()
    cases = tuple(CASES)[:1] if smoke else tuple(CASES)
    seeds = SEEDS[:1] if smoke else SEEDS
    tasks = [(case, seed) for case in cases for seed in seeds]
    rows, coverage, audit, moments = [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as executor:
        for r, c, a, m in (executor.map if executor else map)(train, tasks):
            rows.extend(r)
            coverage.extend(c)
            audit.extend(a)
            moments.extend(m)
    verified = verify_reference(reference, rows, coverage)
    assert len(rows) == len(tasks) * len(BUDGETS) * len(ARMS)
    assert len(verified) == 2 * len(coverage) == 2 * len(tasks) * len(BUDGETS)
    paired, summary = summarize(rows, cases, seeds)
    out.mkdir(parents=True)
    for name, data in (("seeds", rows), ("coverage", coverage), ("block-moments", audit),
                       ("true-moments", moments), ("c1-check", verified), ("paired", paired),
                       ("summary", summary)):
        write(out / f"{name}.csv", data)
    (out / "manifest.json").write_text(json.dumps(dict(
        cases=cases, seeds=seeds, pilot_c2_seeds_excluded=[0, 1, 2], alphas=DOSES,
        log_size=LOG_SIZE, pool_size=POOL_SIZE, update_budgets=BUDGETS, smoke=smoke,
        conceptual_endpoints=len(tasks) * len(BUDGETS) * len(CONTROLS) * len(DOSES),
        unique_endpoints=len(rows), shared_raw_arms=True, passed_c1_endpoints=len(verified),
        primary="Late alpha=0 versus raw, separately per center, equal environment weights",
        bootstrap="20,000 paired seed resamples, jointly across environments, percentile 95%",
        block_control="Retrospective, terminal occurrence means on blocks 1–768 and 769–5376",
        simulator_control="Exact simulator terminal mean; finite replay means may shift",
        reference_sha256={name: sha256((reference / name).read_bytes()).hexdigest()
                          for name in ("coverage.json.gz", "seeds.csv")},
        wall_seconds=perf_counter() - start,
    ), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.out.exists() or args.workers < 1:
        parser.error("use a new output directory and at least one worker")
    if any(environ.get(k) != "1" for k in THREAD_ENV):
        parser.error("set all BLAS thread limits to 1: " + ", ".join(THREAD_ENV))
    run(args.out, args.workers, args.reference, args.smoke)

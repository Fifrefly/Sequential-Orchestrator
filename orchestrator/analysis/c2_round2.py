"""Fixed-log terminal reward controls: empirical mean centering and trajectory cross-fit."""

import argparse
import csv
import json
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
from .c2_reward_variance import (
    ALPHAS,
    BUDGETS,
    FIELDS,
    LOG_SIZE,
    POOL_SIZE,
    SEEDS,
    THREAD_ENV,
    array_digest,
    init,
)

REFERENCE = ROOT / "runs" / "two-week-c2-reward-variance-pilot"
FOLDS = 5
LANES = 64
DOSE = {0.0: "centered-0", 0.5: "centered-0.5", 1.0: "raw"}


def trajectories(log):
    """Recover sampler episodes from interleaved lanes, using start row as ID."""
    s, a, r, nxt, end = (row.reshape(-1, LANES) for row in log)
    done = end.astype(bool)
    assert np.array_equal(end, a >= 4)
    assert np.isin(r, (0, 1)).all() and not r[~done].any()
    assert np.array_equal(nxt == 0, done)
    assert np.array_equal(s[1:], nxt[:-1])
    assert not s[0].any()
    assert np.array_equal(s[1:] == 0, done[:-1])

    rows = np.arange(s.size).reshape(s.shape)
    ids = np.maximum.accumulate(np.where(s == 0, rows, -1), axis=0)
    complete = ids[done]
    clipped = ids[-1, ~done[-1]]
    assert np.array_equal(np.sort(np.r_[complete, clipped]), rows[s == 0])
    return ids.ravel(), {
        "trajectories_started": int((s == 0).sum()),
        "trajectories_completed": int(done.sum()),
        "final_batch_terminals": int(done[-1].sum()),
        "right_clipped_trajectories": len(clipped),
        "right_clipped_rows": int((~done & np.isin(ids, clipped)).sum()),
    }


def pooled_terminal(s, a, r, fold, n, folds=FOLDS):
    """Fit pooled binary labels; each OOF prediction excludes its entire fold."""
    key = fold.astype(np.int64) * n + s
    count = np.bincount(key, minlength=folds * n).reshape(folds, n)
    ones = np.bincount(
        key, weights=np.where(a == 5, r, 1 - r), minlength=folds * n,
    ).reshape(folds, n)
    all_count, all_ones = count.sum(axis=0), ones.sum(axis=0)
    other_count, other_ones = all_count - count, all_ones - ones

    # An unseen history backs off to the other-fold class prior, or to 1/2
    # when there is no other-fold terminal at all.
    total = other_count.sum(axis=1)
    prior = np.divide(other_ones.sum(axis=1), total, out=np.full(folds, .5), where=total > 0)
    support = other_count[fold, s]
    p = np.divide(other_ones[fold, s], support, out=prior[fold], where=support > 0)
    same = all_ones[s] / all_count[s]
    return tuple(np.where(a == 5, z, 1 - z) for z in (same, p, prior[fold])), support


def centered_terminal(s, a, r, n):
    key = 2 * s + a - 4
    count = np.bincount(key, minlength=2 * n)
    wins = np.zeros_like(count)
    np.add.at(wins, key, r)
    seen = count > 0
    p = np.divide(wins, count, out=np.zeros(2 * n), where=seen)
    result, moments = {}, []
    for alpha in ALPHAS:
        m = int(2 * alpha)
        # Exact rational audit, using the common denominator 2*n(s,a).
        # A two-point distribution has variance p(1-p)*(high-low)**2.
        total, successes = count[seen], wins[seen]
        low = (2 - m) * successes
        high = low + m * total
        assert np.array_equal((total - successes) * low + successes * high, 2 * total * successes)
        assert np.array_equal(high - low, m * total)
        lo, hi = low / (2 * total), high / (2 * total)
        empirical_p = p[seen]
        mean = (1 - empirical_p) * lo + empirical_p * hi
        variance = empirical_p * (1 - empirical_p) * (hi - lo)**2
        mean_error = np.max(np.abs(mean - empirical_p))
        variance_error = np.max(np.abs(variance - alpha**2 * empirical_p * (1 - empirical_p)))
        assert max(mean_error, variance_error) < 1e-14
        result[DOSE[alpha]] = (
            r if alpha == 1 else ((2 - m) * wins[key] + m * count[key] * r) / (2 * count[key])
        )
        moments.append({
            "alpha": alpha, "log_terminal_pairs": int(seen.sum()), "exact_rational_identities": True,
            "uniform_log_max_mean_error": mean_error, "uniform_log_max_variance_error": variance_error,
            "uniform_log_weighted_conditional_variance": np.average(variance, weights=total),
        })
    return result, moments, p


def draw_audit(s, a, r, p, doses):
    key = 2 * s + a - 4
    count = np.bincount(key, minlength=p.size)
    observed = count > 0
    raw_mean = np.bincount(key, weights=r, minlength=p.size)[observed] / count[observed]
    p_log = p[observed]
    audits = []
    for alpha in ALPHAS:
        mean = np.bincount(key, weights=doses[DOSE[alpha]], minlength=p.size)[observed] / count[observed]
        error = np.max(np.abs(mean - (p_log + alpha * (raw_mean - p_log))))
        assert error < 1e-10
        shift = mean - raw_mean
        audits.append({
            "alpha": alpha, "drawn_terminals": len(r), "drawn_pairs": int(observed.sum()),
            "drawn_max_mean_formula_error": error,
            "drawn_weighted_abs_shift_from_raw": np.average(np.abs(shift), weights=count[observed]),
            "drawn_max_abs_shift_from_raw": np.max(np.abs(shift)),
            "drawn_weighted_signed_shift_from_raw": np.average(shift, weights=count[observed]),
        })
    return audits


def train(task):
    case, seed, checkpoints = task
    started = perf_counter()
    model = environment(case)
    bank, x, legal = model.bank, model.x, model.legal
    pool = np.random.default_rng(seed + 1000).choice(len(bank.y), POOL_SIZE, p=bank.w)
    log = sample_log(bank, legal, model.next, pool, np.random.default_rng(seed + 2500), LOG_SIZE // LANES)
    assert (legal & (model.mass[:, None] > 0))[log[0], log[1]].all()
    ids, trajectory_audit = trajectories(log)
    starts = np.unique(ids)
    by_start = np.full(LOG_SIZE, -1, dtype=np.int8)
    by_start[starts] = np.random.default_rng(seed + 6500).integers(FOLDS, size=len(starts))
    fold = by_start[ids]
    assert np.array_equal(fold, fold[ids])

    terminal = log[4].astype(bool)
    s, a, r = log[:3, terminal]
    doses, moments, p = centered_terminal(s, a, r, len(x))
    (same, crossfit, prior), support = pooled_terminal(s, a, r, fold[terminal], len(x))
    replacements = {}
    for method, values in dict(doses, pooled_same=same, pooled_crossfit=crossfit).items():
        if method == "raw":
            continue
        replacements[method] = np.full(LOG_SIZE, np.nan)
        replacements[method][terminal] = values

    draws = np.random.default_rng(seed + 4500).integers(LOG_SIZE, size=(max(checkpoints), 128))
    key = {"case": case, "seed": seed, "logged": LOG_SIZE}
    audit = dict(
        **key, **trajectory_audit, terminal_rows=int(terminal.sum()),
        folds=FOLDS, fold_digest=array_digest(fold), trajectory_ids_digest=array_digest(ids),
        **{f"terminals_fold_{f}": int((fold[terminal] == f).sum()) for f in range(FOLDS)},
        crossfit_unseen_rows=int((support == 0).sum()),
        crossfit_unseen_histories=len(np.unique(s[support == 0])),
        same_log_apparent_brier=np.mean((same - r)**2),
        crossfit_heldout_brier=np.mean((crossfit - r)**2),
        crossfit_heldout_prior_brier=np.mean((prior - r)**2),
    )
    learners = {method: init(seed, 48) for method in ("raw", *replacements)}
    coverage, rows, drawn = [], [], []
    for t, index in enumerate(draws, 1):
        s, a, r, nxt, end = log[:, index]
        done = end.astype(bool)
        if t in checkpoints:
            check = dict(**key, update_budget=t)
            coverage.append(dict(
                **check, pool_digest=array_digest(pool), log_digest=array_digest(log),
                replay_digest=array_digest(draws[:t]),
            ))
            replay_ids = draws[:t].ravel()
            replay_ids = replay_ids[terminal[replay_ids]]
            ds, da, dr = log[:3, replay_ids]
            terminal_doses = dict(raw=dr, **{
                name: replacements[name][replay_ids] for name in ("centered-0", "centered-0.5")
            })
            drawn.extend(dict(**check, **d) for d in draw_audit(ds, da, dr, p, terminal_doses))
        for method, (w, target, m, v) in learners.items():
            y = targets(w, target, x[nxt], legal[nxt], r, done)
            if method != "raw":
                y[done] = replacements[method][index[done]]
            update(w, m, v, x[s], a, y, t)
            if t % 50 == 0:
                for dst, src in zip(target, w, strict=True):
                    dst[:] = src
            if t in checkpoints:
                policy = greedy(w, x, legal)
                stats, _ = model.losses(policy)
                root = model.mass[0] * (model.v[0] - model.q[0, policy[0]])
                rows.append(dict(
                    **check, method=method, first="DABC01"[policy[0]], **stats,
                    root_loss=root, branch_loss=stats["loss"] - root,
                    policy="".join(map(str, policy)),
                ))
    print(f"{case} seed {seed}: {perf_counter() - started:.2f}s", flush=True)
    return rows, coverage, [dict(**key, **m) for m in moments], drawn, audit


def archive_check(reference, rows, coverage):
    def key(row):
        return row["case"], int(row["seed"]), int(row["logged"]), int(row["update_budget"])

    with (reference / "coverage.csv").open(newline="") as f:
        archived = {key(r): r for r in csv.DictReader(f)}
    with (reference / "seeds.csv").open(newline="") as f:
        raw = {key(r): r for r in csv.DictReader(f) if float(r["alpha"]) == 1}
    audit = []
    digests = ("pool_digest", "log_digest", "replay_digest")
    current = {key(r): r for r in coverage}
    for row in rows:
        if row["method"] != "raw":
            continue
        k = key(row)
        matching = {name: current[k][name] == archived[k][name] for name in digests}
        policy = row["policy"] == raw[k]["policy"]
        metrics = all(abs(row[m] - float(raw[k][m])) <= 1e-12 for m in FIELDS)
        assert all(matching.values()) and policy and metrics, k
        audit.append(dict(
            case=k[0], seed=k[1], logged=k[2], update_budget=k[3],
            **matching, identical_alpha1_policy=policy, metrics_within_1e_12=metrics,
        ))
    assert len(audit) == len(coverage)
    return audit


def summarize(rows):
    reference = {
        (r["case"], r["seed"], r["update_budget"]): r for r in rows if r["method"] == "raw"
    }
    groups, paired = {}, []
    for r in rows:
        case, t, method = r["case"], r["update_budget"], r["method"]
        groups.setdefault((case, t, method), []).append(r)
        if method != "raw":
            base = reference[case, r["seed"], t]
            paired.append(dict(
                case=case, update_budget=t, method=method, seed=r["seed"],
                same_policy_as_raw=r["policy"] == base["policy"],
                **{f"{f}_delta": r[f] - base[f] for f in FIELDS},
            ))
    return [
        dict(
            case=case, update_budget=t, method=method, n=len(group),
            optimal_seeds=sum(abs(r["loss"]) < 1e-12 for r in group),
            start_D=sum(r["first"] == "D" for r in group),
            **{f: np.mean([r[f] for r in group]) for f in FIELDS},
        )
        for (case, t, method), group in groups.items()
    ], paired


def run(out, workers, reference, pilot):
    started = perf_counter()
    seeds, checkpoints = SEEDS[:1] if pilot else SEEDS, BUDGETS[:1] if pilot else BUDGETS
    tasks = [(case, seed, checkpoints) for case in CASES for seed in seeds]
    rows, coverage, moments, drawn, trajectories_audit = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as executor:
        dispatch = executor.map if executor else map
        for r, c, m, d, a in dispatch(train, tasks):
            rows.extend(r)
            coverage.extend(c)
            moments.extend(m)
            drawn.extend(d)
            trajectories_audit.append(a)
    verified = archive_check(reference, rows, coverage)
    summary, paired = summarize(rows)
    out.mkdir(parents=True)
    for name, records in (
        ("seeds", rows), ("coverage", coverage), ("uniform-log-moments", moments),
        ("realized-draw-moments", drawn), ("trajectory-audit", trajectories_audit),
        ("archive-check", verified), ("summary", summary), ("paired", paired),
    ):
        write(out / f"{name}.csv", records)
    (out / "manifest.json").write_text(json.dumps({
        "pilot": pilot, "cases": list(CASES), "seeds": seeds, "update_budgets": checkpoints,
        "log_size": LOG_SIZE, "workers": workers, "numpy": np.__version__,
        "blas_threads": {k: environ.get(k) for k in THREAD_ENV},
        "pool_size": POOL_SIZE, "pool_seed_offset": 1000, "behavior_seed_offset": 2500,
        "replay_seed_offset": 4500, "init_seed_offset": 73, "fold_seed_offset": 6500,
        "behavior_lanes": LANES, "replay_batch": 128, "target_sync": 50,
        "reference": str(reference), "matching_raw_checkpoints": len(verified),
        "replay": "uniform with replacement over the complete precollected behavior log",
        "continuation": "unchanged sampled Double DQN, each learner's own online/target parameters",
        "centered": "action-specific same-log p_hat + alpha*(r-p_hat) on terminal rows",
        "crossfit": "random five-fold whole episodes; pooled terminal means via binary reward/action",
        "unseen": "other-fold global class prior; 0.5 if no other-fold terminals",
        "scope": "no evaluation labels in fitting; offline folds, not chronological or held-out items",
        "clipped": "keep trailing continuation rows, whose episodes provide no terminal labels",
        "wall_seconds": perf_counter() - started,
    }, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=(1, 2), default=2)
    cli.add_argument("--reference", type=Path, default=REFERENCE)
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    if args.out.exists():
        cli.error("output already exists")
    if any(environ.get(k) != "1" for k in THREAD_ENV):
        cli.error("set all BLAS thread limits to 1: " + ", ".join(THREAD_ENV))
    run(args.out, args.workers, args.reference, args.pilot)

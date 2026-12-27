"""Retrospective centering on terminal occurrences in disjoint realized replay blocks."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from os import environ
from pathlib import Path
from time import perf_counter

import numpy as np

from orchestrator.learning.ddqn import greedy, targets, update
from orchestrator.learning.matched import sample_log
from orchestrator.selection.core import write

from . import CASES
from .attribution import environment
from .c2_reward_variance import (
    ALPHAS,
    BUDGETS,
    LOG_SIZE,
    POOL_SIZE,
    SEEDS,
    THREAD_ENV,
    array_digest,
    init,
)
from .c2_round2 import REFERENCE, archive_check, summarize

METHOD = {0.0: "block-centered-0", 0.5: "block-centered-0.5", 1.0: "raw"}


def prepare_block(log, draw_block, n):
    s, a, r, _, end = log[:, draw_block]
    done = end.astype(bool)
    pairs = 2 * s[done] + a[done] - 4
    count = np.bincount(pairs, minlength=2 * n)[pairs]
    wins = np.bincount(pairs, weights=r[done], minlength=2 * n).astype(np.int64)[pairs]
    result = {1.0: r}
    for alpha in ALPHAS[:-1]:
        m = int(2 * alpha)
        values = r.astype(float)
        values[done] = ((2 - m) * wins + m * count * r[done]) / (2 * count)
        result[alpha] = values
    return result


def audit_block(log, draw_block, transformed):
    # Re-gather actual indices independently and reduce contiguous sorted pairs
    # instead of using the constructor's flattened state/action counts.
    batches, slots = np.nonzero(log[4, draw_block])
    s, a, raw, _, _ = log[:, draw_block[batches, slots]]
    order = np.lexsort((a, s))
    s, a, raw = s[order], a[order], raw[order].astype(np.int64)
    batches, slots = batches[order], slots[order]
    cuts = np.r_[0, 1 + np.flatnonzero((np.diff(s) != 0) | (np.diff(a) != 0))]
    count = np.diff(np.r_[cuts, len(raw)])
    wins = np.add.reduceat(raw, cuts)
    occurrence_count = np.repeat(count, count)
    occurrence_wins = np.repeat(wins, count)
    p = occurrence_wins / occurrence_count
    raw_num = raw * occurrence_count - occurrence_wins
    raw_squares = np.add.reduceat(raw_num**2, cuts)
    raw_variance = raw_squares / count**3
    assert np.array_equal(raw, transformed[1.0][batches, slots])
    group_ids = np.repeat(np.arange(len(cuts)), count)
    _, minibatch_pairs = np.unique(batches * len(cuts) + group_ids, return_inverse=True)
    raw_minibatch_residual = np.bincount(minibatch_pairs, weights=raw - p)
    result = []
    for alpha, values in transformed.items():
        y = values[batches, slots]
        denominator = 2 * occurrence_count
        numerators = np.rint(y * denominator).astype(np.int64)
        np.testing.assert_array_equal(y, numerators / denominator)
        sums = np.add.reduceat(numerators, cuts)
        np.testing.assert_array_equal(sums, 2 * count * wins)
        err_numerator = numerators - 2 * occurrence_wins
        squares = np.add.reduceat(err_numerator**2, cuts)
        np.testing.assert_array_equal(squares, int(2 * alpha)**2 * raw_squares)
        y_sums = np.add.reduceat(y, cuts)
        sum_error = np.max(np.abs(y_sums - wins))
        mean_error = np.max(np.abs(y_sums / count - wins / count))
        variance = np.add.reduceat((y - p)**2, cuts) / count
        variance_error = np.max(np.abs(variance - alpha**2 * raw_variance))
        assert sum_error < 1e-9 and max(mean_error, variance_error) < 1e-13
        minibatch_residual = np.bincount(minibatch_pairs, weights=y - p)
        np.testing.assert_allclose(minibatch_residual, alpha * raw_minibatch_residual, atol=1e-13, rtol=0)
        changed = np.abs(minibatch_residual - raw_minibatch_residual) > 1e-12
        result.append({
            "alpha": alpha,
            "terminal_occurrences": len(raw),
            "distinct_terminal_log_rows": len(np.unique(draw_block[batches, slots])),
            "terminal_pairs": len(cuts),
            "exact_rational_group_sums_and_variances": True,
            "max_float_group_sum_error": sum_error,
            "max_float_group_mean_error": mean_error,
            "max_float_group_variance_error": variance_error,
            "weighted_conditional_terminal_variance": np.average(variance, weights=count),
            "occupied_minibatch_pairs": len(minibatch_residual),
            "minibatch_pair_sums_changed_vs_raw": int(changed.sum()),
            "mean_squared_minibatch_pair_residual_sum": np.mean(minibatch_residual**2),
        })
    return sorted(result, key=lambda record: record["alpha"])


def train(task):
    case, seed = task
    started = perf_counter()
    model = environment(case)
    x, legal, bank = model.x, model.legal, model.bank
    pool = np.random.default_rng(seed + 1000).choice(len(bank.y), POOL_SIZE, p=bank.w)
    log = sample_log(bank, legal, model.next, pool, np.random.default_rng(seed + 2500), LOG_SIZE // 64)
    assert (legal & (model.mass[:, None] > 0))[log[0], log[1]].all()
    assert np.array_equal(log[4], log[1] >= 4)
    draws = np.random.default_rng(seed + 4500).integers(LOG_SIZE, size=(max(BUDGETS), 128))
    learners = {alpha: init(seed, 48) for alpha in ALPHAS}
    common = {"case": case, "seed": seed, "logged": LOG_SIZE}
    rows, coverage, audit = [], [], []
    for lo, hi in zip((0, *BUDGETS[:-1]), BUDGETS, strict=True):
        block = draws[lo:hi]
        transformed = prepare_block(log, block, len(x))
        block_key = {**common, "first_update": lo + 1, "last_update": hi}
        audit.extend({**block_key, **a} for a in audit_block(log, block, transformed))
        coverage.append({
            **common, "update_budget": hi, "pool_digest": array_digest(pool),
            "log_digest": array_digest(log), "replay_digest": array_digest(draws[:hi]),
            "block_digest": array_digest(block),
        })
        for i, ix in enumerate(block):
            t = lo + i + 1
            s, a, r, nxt, end = log[:, ix]
            done = end.astype(bool)
            for alpha, (w, target, m, v) in learners.items():
                y = targets(w, target, x[nxt], legal[nxt], r, done)
                if alpha != 1:
                    y[done] = transformed[alpha][i, done]
                update(w, m, v, x[s], a, y, t)
                if t % 50 == 0:
                    for dst, src in zip(target, w, strict=True):
                        dst[:] = src
                if t == hi:
                    policy = greedy(w, x, legal)
                    stats, _ = model.losses(policy)
                    root = model.mass[0] * (model.v[0] - model.q[0, policy[0]])
                    rows.append({
                        **common, "update_budget": hi, "method": METHOD[alpha], "alpha": alpha,
                        "first": "DABC01"[policy[0]], **stats, "root_loss": root,
                        "branch_loss": stats["loss"] - root, "policy": "".join(map(str, policy)),
                    })
    print(f"{case} seed {seed}: {perf_counter() - started:.2f}s", flush=True)
    return rows, coverage, audit


def run(out, workers, reference, smoke):
    started = perf_counter()
    cases, seeds = (tuple(CASES)[:1], SEEDS[:1]) if smoke else (tuple(CASES), SEEDS)
    tasks = [(case, seed) for case in cases for seed in seeds]
    rows, coverage, audit = [], [], []
    with ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as executor:
        dispatch = executor.map if executor else map
        for r, c, a in dispatch(train, tasks):
            rows.extend(r)
            coverage.extend(c)
            audit.extend(a)
    verified = archive_check(reference, rows, coverage)
    summary, paired = summarize(rows)
    out.mkdir(parents=True)
    for stem, records in (
        ("seeds", rows), ("coverage", coverage), ("block-moments", audit),
        ("archive-check", verified), ("summary", summary), ("paired", paired),
    ):
        write(out / f"{stem}.csv", records)
    (out / "manifest.json").write_text(json.dumps({
        "scope": "Retrospective only; uses labels in preplanned replay blocks, not deployment.",
        "blocks_inclusive": [[1, BUDGETS[0]], [BUDGETS[0] + 1, BUDGETS[1]]],
        "centering": "Per realized replay block and terminal (state, action); duplicates count as occurrences.",
        "not_minibatch_centered": True,
        "residual_diagnostic": "Mean squared sum of target-minus-block-mean per occupied minibatch/pair; "
                               "not parameter-gradient measurements.",
        "smoke": smoke, "cases": cases, "seeds": seeds, "alphas": ALPHAS,
        "log_size": LOG_SIZE, "workers": workers, "numpy": np.__version__,
        "pool_size": POOL_SIZE, "pool_seed_offset": 1000, "behavior_seed_offset": 2500,
        "replay_seed_offset": 4500, "init_seed_offset": 73, "behavior_lanes": 64,
        "replay_batch": 128, "target_sync": 50, "reference": str(reference),
        "matching_raw_checkpoints": len(verified),
        "blas_threads": {k: environ.get(k) for k in THREAD_ENV},
        "wall_seconds": perf_counter() - started,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", choices=(1, 2), type=int, default=2)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists")
    if any(environ.get(k) != "1" for k in THREAD_ENV):
        parser.error("set all BLAS thread limits to 1: " + ", ".join(THREAD_ENV))
    run(args.out, args.workers, args.reference, args.smoke)

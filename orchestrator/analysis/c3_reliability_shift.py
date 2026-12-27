"""Replay frozen C3 source policies under one predeclared reliability shift."""

import argparse
import csv
import json
from collections import Counter
from functools import cache
from itertools import combinations, product
from math import prod
from pathlib import Path

import numpy as np

from orchestrator.analysis import c3_five_expert as c3

SEEDS = tuple(range(3, 27))
PRIMARY = 8
BUDGETS = (PRIMARY, 3, c3.HELD)
METHODS = ("empirical-dp", "ddqn", "empirical-terminal")
# Hold all other mechanisms fixed; move 10pp from the 3-bit expert to
# the 2-bit expert in each regime. Do not select the shift by policy scores.
TARGET = tuple(
    tuple(q + (0, 0, 0, 10, -10)[a] for a, q in enumerate(row)) for row in c3.ACCURACY
)
PROFILES = {"source": c3.ACCURACY, "target": TARGET}
BOOTSTRAP_SEED = 27241
BOOTSTRAP_DRAWS = 20_000


def exact(budget, profile):
    @cache
    def solve(evidence):
        stop = [
            sum(
                weight * prod(row[a] if z == y else 100 - row[a] for a, z in evidence)
                for weight, row in zip(c3.REGIME_WEIGHTS, profile, strict=True)
            )
            * 100 ** (len(c3.COST) - len(evidence))
            for y in range(2)
        ]
        choices = list(zip(stop, c3.STOP, strict=True))
        for a in c3.moves(budget, evidence)[: -len(c3.STOP)]:
            choices.append(
                (sum(solve(tuple(sorted((*evidence, (a, z)))))[0] for z in range(2)), a)
            )
        return max(choices, key=lambda entry: entry[0])

    return solve(())[0], lambda h: solve(tuple(sorted(h)))[1]


def worlds(profile):
    weights = {}
    for regime, y, responses in product(range(len(profile)), range(2), c3.RESPONSES):
        p = c3.REGIME_WEIGHTS[regime]
        for a, z in enumerate(responses):
            q = profile[regime][a]
            p *= q if z == y else 100 - q
        weights[regime, y, responses] = p
    if sum(weights.values()) != c3.DENOMINATOR or min(weights.values()) <= 0:
        raise ValueError("expected normalized distributions with full common support")
    return weights


def replay(budget, policy, weights):
    wins = calls = bits = peak = 0
    visits = Counter()
    for (_, y, responses), p in weights.items():
        history, seen, cost = (), set(), 0
        while True:
            visits[history] += p
            a = policy(history)
            if a in c3.STOP:
                wins += p * (a == c3.STOP[y])
                calls += p * len(seen)
                bits += p * cost
                peak = max(peak, len(seen))
                break
            if (
                a not in c3.CALLS
                or a in seen
                or len(seen) >= c3.CALL_CAP
                or cost + c3.COST[a] > budget
            ):
                raise ValueError(f"illegal action {a} for {budget=} at {history=}")
            seen.add(a)
            cost += c3.COST[a]
            history += ((a, responses[a]),)
    return {
        "wins": wins,
        "calls_num": calls,
        "bits_num": bits,
        "peak_calls": peak,
    }, visits


def best_open_loop(budget, weights):
    wins = 0
    for k in range(c3.CALL_CAP + 1):
        for subset in combinations(c3.CALLS, k):
            if sum(c3.COST[a] for a in subset) > budget:
                continue
            observations = {}
            for (_, y, r), p in weights.items():
                observations.setdefault(tuple(r[a] for a in subset), [0, 0])[y] += p
            wins = max(wins, sum(map(max, observations.values())))
    return wins


def support(policy, visits, counts):
    unsupported = sum(
        p
        for h, p in visits.items()
        if h not in counts or not counts[h][policy(h)].sum()
    )
    return {
        "unsupported_decisions_num": unsupported,
        "visited_decisions_num": sum(visits.values()),
        "supported_decision_fraction": 1 - unsupported / sum(visits.values()),
    }


def overlap(source, target):
    return {
        "common_worlds": len(source.keys() & target.keys()),
        "total_worlds": len(source.keys() | target.keys()),
        "overlap_num": sum(min(p, target[w]) for w, p in source.items()),
        "min_target_to_source_ratio": min(target[w] / p for w, p in source.items()),
        "max_target_to_source_ratio": max(target[w] / p for w, p in source.items()),
    }


def load_baseline(path):
    config = json.loads((path / "config.json").read_text())
    expected = {
        "source": list(c3.SOURCE),
        "held_out": c3.HELD,
        "seeds": list(SEEDS),
        "denominator": c3.DENOMINATOR,
        "costs": list(c3.COST),
        "call_cap": c3.CALL_CAP,
        "regime_weights": list(c3.REGIME_WEIGHTS),
        "accuracy_percent": list(map(list, c3.ACCURACY)),
        "behavior_extra_stop_probability": c3.BEHAVIORS,
        "policy_order": "keys from layout((budget,))",
        "log_size": 65_536,
        "updates": 5376,
        "batch": 128,
        "target_sync": 50,
        "log_columns": [
            "source_state_id",
            "action_id",
            "reward",
            "successor_id_or_minus_one",
        ],
    }
    for field, value in expected.items():
        if config[field] != value:
            raise ValueError(f"baseline {field} is not the frozen main experiment")
    with (path / "metrics.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    ledger = {
        (int(row["seed"]), row["behavior"], int(row["budget"]), row["method"]): row
        for row in rows
    }
    required = set(product(SEEDS, c3.BEHAVIORS, BUDGETS, (*METHODS, "oracle")))
    if len(rows) != len(ledger) or ledger.keys() != required:
        raise ValueError(
            "baseline ledger must contain the complete unique endpoint grid"
        )
    return config, ledger


def metric_row(policy, budget, weights, optima, pooled):
    row = {}
    for profile, mass in weights.items():
        result, visits = replay(budget, policy, mass)
        gap = optima[profile] - result["wins"]
        if gap < 0:
            raise ValueError("replay exceeded profile optimum")
        row.update(
            {
                f"{profile}_{k}": v
                for k, v in (result | support(policy, visits, pooled)).items()
            }
        )
        row[f"{profile}_gap_num"] = gap
    row["accuracy_drop_num"] = row["source_wins"] - row["target_wins"]
    row["gap_increase_num"] = row["target_gap_num"] - row["source_gap_num"]
    return row


def summarize(rows):
    index = {(r["seed"], r["behavior"], r["budget"], r["method"]): r for r in rows}
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(SEEDS), size=(BOOTSTRAP_DRAWS, len(SEEDS))
    )
    output = []

    def add(budget, behavior, method, contrast, metric, values):
        lo, hi = np.percentile(values[draws].mean(axis=1), (2.5, 97.5))
        output.append(
            {
                "budget": budget,
                "behavior": behavior,
                "method": method,
                "contrast": contrast,
                "metric": metric,
                "n": len(values),
                "mean_pp": values.mean(),
                "lo_pp": lo,
                "hi_pp": hi,
                "negative": int((values < 0).sum()),
                "zero": int((values == 0).sum()),
                "positive": int((values > 0).sum()),
            }
        )

    for budget in BUDGETS:
        for metric in (
            "source_gap_num",
            "target_gap_num",
            "accuracy_drop_num",
            "gap_increase_num",
        ):
            values = {
                (b, m): np.array([index[s, b, budget, m][metric] for s in SEEDS])
                * (100 / c3.DENOMINATOR)
                for b, m in product(c3.BEHAVIORS, METHODS)
            }
            for (b, m), arr in values.items():
                add(budget, b, m, "level", metric, arr)
            for b in c3.BEHAVIORS:
                add(
                    budget,
                    b,
                    "empirical-terminal vs ddqn",
                    "method_difference",
                    metric,
                    values[b, "empirical-terminal"] - values[b, "ddqn"],
                )
            for m in METHODS:
                add(
                    budget,
                    "stop-biased vs uniform",
                    m,
                    "behavior_difference",
                    metric,
                    values["stop-biased", m] - values["uniform", m],
                )
    return output


def run(source, out):
    config, ledger = load_baseline(source)
    weights = {p: worlds(profile) for p, profile in PROFILES.items()}
    diagnostics, references = [], []
    source_layout = c3.layout(c3.SOURCE)
    layouts = {b: c3.layout((b,)) for b in BUDGETS}
    oracles, optima = {}, {}
    for b in BUDGETS:
        optima[b], oracles[b] = {}, {}
        for p, profile in PROFILES.items():
            optima[b][p], oracles[b][p] = exact(b, profile)
            if optima[b][p] != replay(b, oracles[b][p], weights[p])[0]["wins"]:
                raise RuntimeError("Bellman solution failed full-world replay")
            fixed = best_open_loop(b, weights[p])
            if fixed > optima[b][p]:
                raise RuntimeError("fixed expert set exceeded Bellman optimum")
            diagnostics.append(
                {
                    "budget": b,
                    "profile": p,
                    "optimum_num": optima[b][p],
                    "best_fixed_num": fixed,
                }
            )
        for train_profile, policy in oracles[b].items():
            for eval_profile, mass in weights.items():
                result, _ = replay(b, policy, mass)
                references.append(
                    dict(
                        budget=b,
                        oracle_profile=train_profile,
                        evaluation_profile=eval_profile,
                        gap_num=optima[b][eval_profile] - result["wins"],
                        **result,
                    )
                )
    rows, oracle_coverage = [], []
    for seed in SEEDS:
        previous_draw_digest = None
        for behavior in c3.BEHAVIORS:
            stem = source / f"{seed}-{behavior}"
            with np.load(f"{stem}.npz", allow_pickle=False) as data:
                log, draws = data["log"], data["draws"]
            if log.shape != (config["log_size"], 4) or draws.shape != (
                config["updates"],
                config["batch"],
            ):
                raise ValueError(f"unexpected log or replay shape in {stem}")
            log_digest, draw_digest = c3.digest(log), c3.digest(draws)
            if previous_draw_digest is not None and previous_draw_digest != draw_digest:
                raise ValueError("behavior arms do not share replay draws")
            previous_draw_digest = draw_digest
            _, pooled = c3.empirical_stats(source_layout, log)
            for budget, space in layouts.items():
                with np.load(
                    f"{stem}-budget-{budget}-policies.npz", allow_pickle=False
                ) as data:
                    actions = {m: data[m] for m in (*METHODS, "oracle")}
                for method, arr in actions.items():
                    if (
                        arr.shape != (len(space.keys),)
                        or not np.issubdtype(arr.dtype, np.integer)
                        or (arr < 0).any()
                        or (arr >= space.legal.shape[1]).any()
                        or not space.legal[np.arange(len(arr)), arr].all()
                    ):
                        raise ValueError(
                            f"invalid policy at {stem}, {budget=}, {method=}"
                        )
                    policy = {
                        h: int(a) for (_, h), a in zip(space.keys, arr, strict=True)
                    }.__getitem__
                    old = ledger[seed, behavior, budget, method]
                    result = metric_row(policy, budget, weights, optima[budget], pooled)
                    if (
                        result["source_wins"] != int(old["wins"])
                        or result["source_gap_num"] != int(old["gap_num"])
                        or policy(()) != int(old["first"])
                        or log_digest != old["log_digest"]
                        or draw_digest != old["replay_digest"]
                    ):
                        raise ValueError(
                            f"source ledger mismatch at {stem}, {budget=}, {method=}"
                        )
                    if method != "oracle":
                        rows.append(
                            dict(
                                seed=seed,
                                behavior=behavior,
                                budget=budget,
                                method=method,
                                first_action=policy(()),
                                log_digest=log_digest,
                                replay_digest=draw_digest,
                                policy_digest=c3.digest(arr),
                                **result,
                            )
                        )
                for p, policy in oracles[budget].items():
                    for q, mass in weights.items():
                        _, visits = replay(budget, policy, mass)
                        oracle_coverage.append(
                            dict(
                                seed=seed,
                                behavior=behavior,
                                budget=budget,
                                oracle_profile=p,
                                evaluation_profile=q,
                                **support(policy, visits, pooled),
                            )
                        )

    out.mkdir(parents=True, exist_ok=False)
    for name, data in (
        ("metrics", rows),
        ("paired-summary", summarize(rows)),
        ("exact-environments", diagnostics),
        ("oracle-cross-replay", references),
        ("oracle-source-log-overlap", oracle_coverage),
    ):
        c3.write_csv(out / f"{name}.csv", data)
    manifest = {
        "source_run": str(source),
        "source_accuracy_percent": c3.ACCURACY,
        "target_accuracy_percent": TARGET,
        "shift": "Add 10pp to expert index 3 and subtract 10pp from index 4 in each regime.",
        "costs": c3.COST,
        "call_cap": c3.CALL_CAP,
        "regime_weights": c3.REGIME_WEIGHTS,
        "denominator": c3.DENOMINATOR,
        "primary_budget": PRIMARY,
        "budgets": BUDGETS,
        "budget_roles": {
            8: "reliability-only primary",
            3: "reliability-only secondary",
            5: "already-held-out budget; both profiles use same frozen policy",
        },
        "seeds": SEEDS,
        "behaviors": c3.BEHAVIORS,
        "log_size": config["log_size"],
        "updates": config["updates"],
        "source_rows_independently_replayed": len(ledger),
        "world_overlap": overlap(weights["source"], weights["target"]),
        "bootstrap": {
            "draws": BOOTSTRAP_DRAWS,
            "seed": BOOTSTRAP_SEED,
            "unit": "paired seed",
            "interval": "unadjusted two-sided percentile 95%",
        },
        "policy_provenance": "Frozen source-only action arrays; no target fitting or adaptation.",
        "references": "Profile-specific exact oracles; only target oracle has target information.",
        "gap": "Within-profile oracle wins less policy wins.",
        "accuracy_drop": "Source wins less target wins, same policy; may be negative.",
        "gap_increase": "Target oracle gap less source oracle gap, same policy.",
        "mass_units": "Divide *_num and wins by denominator; decision mass includes stop.",
        "log_overlap": "On-policy decision occupancy with at least one pooled source-log transition.",
    }
    (out / "config.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.out)


if __name__ == "__main__":
    main()

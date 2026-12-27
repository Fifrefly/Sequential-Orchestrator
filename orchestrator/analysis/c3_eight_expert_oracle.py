"""Certify a bounded eight-expert C3 expansion without training."""

import argparse
import csv
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from itertools import combinations, product
from math import factorial, prod
from pathlib import Path

from orchestrator.analysis import c3_five_expert as source

History = tuple[tuple[int, int], ...]
Policy = Callable[[History], int]
BUDGETS = tuple(sorted((*source.SOURCE, source.HELD)))
SOURCE_WINS = dict(
    zip(BUDGETS, (157400000000, 165839120000, 169159040000), strict=True)
)
SOURCE_DENOMINATOR = 200000000000


@dataclass(frozen=True)
class Model:
    costs: tuple[int, ...]
    accuracy: tuple[tuple[int, ...], ...]
    weights: tuple[int, ...]
    call_cap: int

    @property
    def denominator(self):
        return 2 * sum(self.weights) * 100 ** len(self.costs)

    @property
    def stop(self):
        return len(self.costs), len(self.costs) + 1


EXTRA_COSTS = (2, 2, 2)
CYCLIC = ((86, 62, 62), (62, 86, 62), (62, 62, 86))
# Mirror only the appended columns' regime assignments, not regime priors.
EXTRAS = {"neutral": ((50, 50, 50),) * 3, "cyclic": CYCLIC, "mirrored": CYCLIC[::-1]}
MODELS = {
    "source": Model(
        source.COST, source.ACCURACY, source.REGIME_WEIGHTS, source.CALL_CAP
    )
}
MODELS.update(
    {
        name: Model(
            source.COST + EXTRA_COSTS,
            tuple(a + b for a, b in zip(source.ACCURACY, extra, strict=True)),
            source.REGIME_WEIGHTS,
            source.CALL_CAP,
        )
        for name, extra in EXTRAS.items()
    }
)


@dataclass(frozen=True)
class Solution:
    wins: int
    policy: Policy
    states: int


def exact(model: Model, budget: int) -> Solution:
    """Maximize unconditional win mass using order-invariant binary evidence."""
    n = len(model.costs)
    scale = [100 ** (n - depth) for depth in range(min(model.call_cap, n) + 1)]

    @cache
    def solve(evidence):
        stop_scores = [
            scale[len(evidence)]
            * sum(
                weight * prod(row[a] if z == y else 100 - row[a] for a, z in evidence)
                for row, weight in zip(model.accuracy, model.weights, strict=True)
            )
            for y in range(2)
        ]
        best = max(zip(stop_scores, model.stop, strict=True), key=lambda pair: pair[0])
        seen = {a for a, _ in evidence}
        remaining = budget - sum(model.costs[a] for a in seen)
        if len(evidence) < model.call_cap:
            for a, cost in enumerate(model.costs):
                if a not in seen and cost <= remaining:
                    score = sum(
                        solve(tuple(sorted((*evidence, (a, z)))))[0] for z in range(2)
                    )
                    if score > best[0]:
                        best = score, a
        return best

    wins = solve(())[0]
    return Solution(
        wins, lambda h: solve(tuple(sorted(h)))[1], solve.cache_info().currsize
    )


@dataclass(frozen=True)
class World:
    regime: int
    truth: int
    responses: tuple[int, ...]
    mass: int


def full_worlds(model: Model) -> tuple[World, ...]:
    rows = []
    for regime, weight in enumerate(model.weights):
        profile = model.accuracy[regime]
        for truth, responses in product(
            range(2), product(range(2), repeat=len(model.costs))
        ):
            mass = weight
            for response, accuracy in zip(responses, profile, strict=True):
                mass *= accuracy if response == truth else 100 - accuracy
            rows.append(World(regime, truth, responses, mass))
    if (
        any(row.mass <= 0 for row in rows)
        or sum(row.mass for row in rows) != model.denominator
    ):
        raise ValueError("expected a normalized full-support world distribution")
    return tuple(rows)


def replay(model: Model, budget: int, policy: Policy, worlds: tuple[World, ...]):
    """Follow ordered actions in every full world without using Bellman masses."""
    wins = terminal_mass = calls_num = bits_num = peak_calls = peak_bits = 0
    visits = Counter()
    called = set()
    for world in worlds:
        history, used, spent = (), set(), 0
        while True:
            visits[history] += world.mass
            action = policy(history)
            if action in model.stop:
                terminal_mass += world.mass
                wins += world.mass * (action == model.stop[world.truth])
                calls_num += world.mass * len(used)
                bits_num += world.mass * spent
                peak_calls = max(peak_calls, len(used))
                peak_bits = max(peak_bits, spent)
                break
            if (
                action not in range(len(model.costs))
                or action in used
                or len(used) >= model.call_cap
                or spent + model.costs[action] > budget
            ):
                raise ValueError(
                    f"illegal replay action {action} at {budget=}, {history=}"
                )
            spent += model.costs[action]
            used.add(action)
            called.add(action)
            history += ((action, world.responses[action]),)
    if (
        terminal_mass != model.denominator
        or visits[()] != terminal_mass
        or sum(visits.values()) != terminal_mass + calls_num
    ):
        raise ValueError("replayed probability mass does not balance")
    return {
        "wins": wins,
        "terminal_mass": terminal_mass,
        "calls_num": calls_num,
        "bits_num": bits_num,
        "peak_calls": peak_calls,
        "peak_bits": peak_bits,
        "visited_histories": len(visits),
        "called_experts": " ".join(map(str, sorted(called))),
    }


def fixed_reference(model: Model, budget: int, worlds: tuple[World, ...]):
    """Score each legal fixed subset with its Bayes classifier from full worlds."""
    best, winner = -1, ()
    evidence_states = ordered_histories = subset_count = 0
    for size in range(model.call_cap + 1):
        for subset in combinations(range(len(model.costs)), size):
            if sum(model.costs[a] for a in subset) > budget:
                continue
            subset_count += 1
            evidence_states += 2**size
            ordered_histories += factorial(size) * 2**size
            bins = {}
            for world in worlds:
                key = tuple(world.responses[a] for a in subset)
                bins.setdefault(key, [0, 0])[world.truth] += world.mass
            wins = sum(map(max, bins.values()))
            if wins > best:
                best, winner = wins, subset
    return best, winner, subset_count, evidence_states, ordered_histories


def check_source_marginal(worlds, source_worlds):
    n = len(source.COST)
    observed = Counter()
    for w in worlds:
        observed[w.regime, w.truth, w.responses[:n]] += w.mass
    expected = {
        (w.regime, w.truth, w.responses): w.mass * 100 ** (len(worlds[0].responses) - n)
        for w in source_worlds
    }
    if observed != expected:
        raise ValueError("original five-expert joint law changed")


def certify():
    worlds = {name: full_worlds(model) for name, model in MODELS.items()}
    if MODELS["source"].denominator != SOURCE_DENOMINATOR:
        raise ValueError("source denominator changed")
    for rows in worlds.values():
        check_source_marginal(rows, worlds["source"])
    rows = []
    for budget in BUDGETS:
        source_solution = exact(MODELS["source"], budget)
        if source_solution.wins != SOURCE_WINS[budget]:
            raise ValueError(f"source oracle disagrees with frozen ledger at {budget=}")
        for name, model in MODELS.items():
            solution = source_solution if name == "source" else exact(model, budget)
            result = replay(model, budget, solution.policy, worlds[name])
            fixed, subset, count, states, histories = fixed_reference(
                model, budget, worlds[name]
            )
            base = SOURCE_WINS[budget] * (model.denominator // SOURCE_DENOMINATOR)

            def embedded(history, policy=source_solution.policy, stop=model.stop):
                action = policy(history)
                if action in MODELS["source"].stop:
                    return stop[action - len(source.COST)]
                return action

            original = replay(model, budget, embedded, worlds[name])["wins"]
            if not (
                solution.wins == result["wins"] >= max(fixed, base)
                and solution.states == states
                and original == base
            ):
                raise ValueError(f"failed certification at {budget=}, {name=}")
            rows.append(
                dict(
                    budget=budget,
                    profile=name,
                    denominator=model.denominator,
                    full_worlds=len(worlds[name]),
                    evidence_states=states,
                    ordered_histories=histories,
                    legal_fixed_subsets=count,
                    first_action=solution.policy(()),
                    oracle_num=solution.wins,
                    fixed_num=fixed,
                    best_fixed_subset=" ".join(map(str, subset)),
                    embedded_source_num=original,
                    oracle_minus_fixed_num=solution.wins - fixed,
                    oracle_minus_source_num=solution.wins - base,
                    **result,
                )
            )
        original, neutral, cyclic, mirror = rows[-len(MODELS) :]
        ratio = neutral["denominator"] // original["denominator"]
        for metric in ("oracle_num", "fixed_num"):
            if (
                neutral[metric] != original[metric] * ratio
                or cyclic[metric] != mirror[metric]
            ):
                raise ValueError(
                    f"neutral nesting or mirror invariance failed at {budget=}: {metric}"
                )
    return rows


def run(out: Path):
    rows = certify()
    out.mkdir(parents=True, exist_ok=False)
    with (out / "exact.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "config.json").write_text(
        json.dumps(
            {
                "budgets": BUDGETS,
                "call_cap": source.CALL_CAP,
                "regime_weights": source.REGIME_WEIGHTS,
                "prior": "Balanced binary truth; independent binary responses given regime and truth.",
                "profiles": {
                    name: {
                        "costs": model.costs,
                        "accuracy_percent": model.accuracy,
                        "denominator": model.denominator,
                    }
                    for name, model in MODELS.items()
                },
                "expansion": "Append three 2-bit experts; neutral 50/50/50 or cyclic 86/62/62.",
                "mirror": "Reverse cyclic extra columns' regime assignments; equivalent to swapping extra IDs 5 and 7.",
                "source_ledger": "runs/two-week-c3-five-expert-main-24/metrics.csv",
                "observed_source_oracle_numerators": SOURCE_WINS,
                "observed_source_denominator": SOURCE_DENOMINATOR,
                "mass_units": "Divide *_num, wins and terminal_mass by the row denominator.",
                "actions": "Zero-based expert IDs, then stop 0 and stop 1 at N and N+1; stop first on ties.",
                "fixed_baseline": "Best legal fixed subset with an observation-dependent Bayes terminal classifier.",
                "scope": "Local exact scalability through eight experts at cap four; no learning or runtime extrapolation.",
            },
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()

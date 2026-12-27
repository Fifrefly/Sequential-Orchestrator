import csv
import gzip
import json
import os
from pathlib import Path

import numpy as np
import pytest

from orchestrator.analysis.attribution import environment
from orchestrator.analysis.c1_fixed_replay import (
    DP,
    METHODS,
    array_digest,
    fixed_training,
)
from orchestrator.analysis.p1_learning import oracle_successors
from orchestrator.analysis.r2_learning import Observed
from orchestrator.learning.ddqn import greedy, targets, update, weights
from orchestrator.learning.matched import sample_log


def test_fixed_ddqn_matches_separately_initialized_endpoints():
    case, seed = "high", 2
    model = environment(case)
    pool = np.random.default_rng(seed + 1000).choice(
        len(model.bank.y), 4000, p=model.bank.w
    )
    full = sample_log(
        model.bank,
        model.legal,
        model.next,
        pool,
        np.random.default_rng(seed + 2500),
        40,
    )
    for size in (1024, 2560):
        log = full[:, :size]
        observed = Observed(len(model.x))
        observed.add(log)
        result = fixed_training(
            model, seed, log, (25, 65), observed, oracle_successors(model)
        )
        for budget, policies, updates, trace in result:
            w = weights(np.random.default_rng(seed + 73))
            target = [p.copy() for p in w]
            m, v = ([np.zeros_like(p) for p in w] for _ in range(2))
            rng = np.random.default_rng(seed + 4500)
            counts = np.zeros_like(updates)
            indices = []
            for t in range(1, budget + 1):
                ids = rng.integers(size, size=128)
                indices.append(ids)
                s, a, r, ns, end = log[:, ids]
                np.add.at(counts, (s, a), 1)
                y = targets(
                    w, target, model.x[ns], model.legal[ns], r, end.astype(bool)
                )
                update(w, m, v, model.x[s], a, y, t)
                if t % 50 == 0:
                    target = [p.copy() for p in w]
            np.testing.assert_array_equal(indices, trace)
            np.testing.assert_array_equal(counts, updates)
            np.testing.assert_array_equal(
                greedy(w, model.x, model.legal), policies["ddqn48"]
            )
            assert (trace[0] >= 64).any()


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def evaluate_direct(model, policy):
    result = np.zeros(3)
    visited = {}
    for i, (messages, label, weight) in enumerate(
        zip(model.bank.msg, model.bank.y, model.bank.w, strict=True)
    ):
        if not weight:
            continue
        history = ()
        while True:
            state = model.index[history]
            visited[state] = visited.get(state, 0) + weight
            action = policy[state]
            if action >= 4:
                result += weight * np.array(
                    (
                        action == label + 4,
                        *model.budget.spent(tuple(a for a, _ in history)),
                    )
                )
                break
            history += ((action, messages[action]),)
    return result, visited


def test_pilot_artifacts():
    path = os.environ.get("C1_PILOT_CHECK")
    if not path:
        pytest.skip("set C1_PILOT_CHECK to a C1 output directory")
    out = Path(path)
    manifest = json.loads((out / "manifest.json").read_text())
    snapshots = json.loads(gzip.decompress((out / "coverage.json.gz").read_bytes()))
    seeds, sizes, budgets = (manifest[k] for k in ("seeds", "sizes", "update_budgets"))
    rows = read_csv(out / "seeds.csv")
    branches = read_csv(out / "branches.csv")

    def key(r):
        return r["case"], *(int(r[k]) for k in ("seed", "logged", "update_budget"))

    cells = {
        (case, seed, size, budget)
        for case in manifest["cases"]
        for seed in seeds
        for size in sizes
        for budget in budgets
    }
    by_cell = {key(r): r for r in snapshots["snapshots"]}
    assert set(by_cell) == cells and len(by_cell) == len(snapshots["snapshots"])
    by_policy = {(*key(r), r["method"]): r for r in rows}
    assert set(by_policy) == {
        (*cell, method) for cell in cells for method in (*METHODS, DP)
    }
    assert len(by_policy) == len(rows)
    by_branch = {}
    for row in branches:
        group = by_branch.setdefault((*key(row), row["method"]), {})
        assert row["history"] not in group
        group[row["history"]] = row
    assert set(by_branch) == set(by_policy)
    for case in manifest["cases"]:
        model = environment(case)
        support = np.argwhere(model.legal & (model.mass[:, None] > 0))
        assert snapshots["layouts"][case] == support.tolist()
        s_ix, a_ix = support.T
        for seed in seeds:
            pool = np.random.default_rng(seed + manifest["pool_seed_offset"]).choice(
                len(model.bank.y), manifest["pool_size"], p=model.bank.w
            )
            log = sample_log(
                model.bank,
                model.legal,
                model.next,
                pool,
                np.random.default_rng(seed + 2500),
                max(sizes) // 64,
            )
            for size in sizes:
                prefix = log[:, :size]
                independently_generated = sample_log(
                    model.bank,
                    model.legal,
                    model.next,
                    pool,
                    np.random.default_rng(seed + 2500),
                    size // 64,
                )
                np.testing.assert_array_equal(prefix, independently_generated)
                seen = np.zeros_like(model.legal, dtype=int)
                np.add.at(seen, (prefix[0], prefix[1]), 1)
                dp_policies = set()
                for budget in budgets:
                    cell = case, seed, size, budget
                    c = by_cell[cell]
                    replay = np.random.default_rng(seed + 4500).integers(
                        size, size=(budget, 128)
                    )
                    train_s, train_a = prefix[:2, replay.ravel()]
                    updated = np.zeros_like(seen)
                    np.add.at(updated, (train_s, train_a), 1)
                    assert (
                        updated.sum() == budget * 128 and not updated[seen == 0].any()
                    )
                    assert c["pool_digest"] == array_digest(pool)
                    assert c["log_digest"] == array_digest(prefix)
                    assert c["replay_digest"] == array_digest(replay)
                    np.testing.assert_array_equal(c["log_counts"], seen[s_ix, a_ix])
                    np.testing.assert_array_equal(
                        c["update_counts"], updated[s_ix, a_ix]
                    )
                    for method in (*METHODS, DP):
                        r = by_policy[(*cell, method)]
                        assert int(r["updates"]) == (0 if method == DP else budget)
                        assert int(r["replay_draws"]) == (
                            0 if method == DP else budget * 128
                        )
                        assert int(r["updated_pairs"]) == (
                            0 if method == DP else np.count_nonzero(updated)
                        )
                        assert int(r["logged_pairs"]) == np.count_nonzero(seen)
                        if method == DP:
                            dp_policies.add(r["policy"])
                        policy = np.array(list(r["policy"]), dtype=int)
                        assert model.legal[np.arange(len(policy)), policy].all()
                        value, visited = evaluate_direct(model, policy)
                        np.testing.assert_allclose(
                            value,
                            [
                                float(r[k])
                                for k in ("accuracy", "compute", "communication")
                            ],
                            atol=1e-12,
                            rtol=0,
                        )
                        assert float(r["loss"]) == pytest.approx(
                            model.v[0] - value[0], abs=1e-12
                        )
                        actual_branches = by_branch[(*cell, method)]
                        branch_labels = set()
                        for s, h in enumerate(model.hist):
                            if s not in visited and not (
                                tuple(a for a, _ in h) == (0, 1) and model.mass[s]
                            ):
                                continue
                            label = "".join("DABC"[a] + str(m) for a, m in h) or "-"
                            branch_labels.add(label)
                            b = actual_branches[label]
                            a = policy[s]
                            assert (
                                b["on_policy"] == str(s in visited)
                                and b["action"] == "DABC01"[a]
                            )
                            assert float(b["gap"]) == pytest.approx(
                                model.v[s] - model.q[s, a], abs=1e-12
                            )
                            assert float(b["regret"]) == pytest.approx(
                                visited.get(s, 0) * (model.v[s] - model.q[s, a]),
                                abs=1e-12,
                            )
                            assert int(b["log_count"]) == seen[s, a]
                            assert int(b["update_count"]) == (
                                0 if method == DP else updated[s, a]
                            )
                        assert set(actual_branches) == branch_labels
                        assert sum(
                            float(b["regret"]) for b in actual_branches.values()
                        ) == pytest.approx(float(r["loss"]), abs=1e-12)
                assert len(dp_policies) == 1

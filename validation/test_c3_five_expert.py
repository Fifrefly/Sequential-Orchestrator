"""Checks for the C3 five-expert model and treatment pairing."""

import csv
import itertools

import numpy as np
import pytest

from orchestrator.analysis import c3_five_expert as c3


def test_world_has_full_support_and_expert_specialization():
    assert [row.index(max(row)) for row in c3.ACCURACY] == [0, 1, 2]
    assert len(c3.COST) == 5
    for r, y, bits in itertools.product(range(3), range(2), c3.RESPONSES):
        assert c3.world_mass(r, y, bits) > 0


def test_boundaries_and_distinct_transfer_budget():
    assert c3.moves(0, ()) == c3.STOP
    assert c3.exact(0)[0] * 2 == c3.DENOMINATOR
    assert c3.exact(1)[0] * 1000 == 706 * c3.DENOMINATOR
    three = ((0, 1), (1, 0), (2, 1))
    assert c3.moves(3, three) == c3.STOP
    assert c3.moves(5, three) == (3, *c3.STOP)
    assert c3.moves(8, three) == (3, 4, *c3.STOP)
    assert c3.moves(8, three + ((3, 0),)) == c3.STOP
    with pytest.raises(ValueError, match="illegal replay action"):
        c3.replay(5, lambda _: 0)
    with pytest.raises(ValueError, match="illegal replay action"):
        c3.replay(8, lambda h: len(h))


@pytest.mark.parametrize("budget", [0, 1, *c3.SOURCE, c3.HELD])
def test_exact_optimum_replays_on_all_worlds(budget):
    optimum, oracle = c3.exact(budget)
    stats, visits = c3.replay(budget, oracle)
    assert optimum == stats["wins"]
    assert stats["peak_calls"] <= c3.CALL_CAP
    assert stats["bits"] <= budget
    assert visits[()] == c3.DENOMINATOR
    assert sum(visits.values()) / c3.DENOMINATOR == pytest.approx(1 + stats["calls"])


def test_target_has_positive_adaptivity_with_overlapping_paths():
    optimum, oracle = c3.exact(c3.HELD)
    assert optimum > c3.best_open_loop(c3.HELD)
    _, visits = c3.replay(c3.HELD, oracle)
    paths = [h for h in visits if oracle(h) in c3.STOP]
    subsets = {frozenset(a for a, _ in h) for h in paths}
    assert len(subsets) > 1
    assert len(set.intersection(*map(set, subsets))) >= 1
    assert any(len(h) == c3.CALL_CAP for h in paths)


def test_paired_replay_uses_only_fixed_source_logs(tmp_path):
    out = tmp_path / "c3"
    c3.run(out, [0], 2048, 5)
    source = c3.layout(c3.SOURCE)
    uniform = np.load(out / "0-uniform.npz")
    biased = np.load(out / "0-stop-biased.npz")
    assert not np.array_equal(uniform["log"], biased["log"])
    np.testing.assert_array_equal(uniform["draws"], biased["draws"])
    for trial in (uniform, biased):
        s, a, r, ns = trial["log"].T
        assert s.size == 2048
        assert source.legal[s, a].all()
        assert np.count_nonzero(ns == -1) == np.count_nonzero(a >= len(c3.COST))
        assert ((r == 0) | (a >= len(c3.COST))).all()
        assert [source.keys[i][0] for i in s] == list(c3.SOURCE) * 1024
    assert np.count_nonzero(biased["log"][:, 3] == -1) > np.count_nonzero(
        uniform["log"][:, 3] == -1
    )
    with (out / "metrics.csv").open() as f:
        metrics = list(csv.DictReader(f))
    for behavior, trial in (("uniform", uniform), ("stop-biased", biased)):
        nn = [
            r
            for r in metrics
            if r["behavior"] == behavior
            and r["held_out"] == "True"
            and r["method"] in ("ddqn", "empirical-terminal")
        ]
        assert len(nn) == 2
        assert all(r["log_digest"] == c3.digest(trial["log"]) for r in nn)
        assert all(r["replay_digest"] == c3.digest(trial["draws"]) for r in nn)
        assert all(int(r["gap_num"]) >= 0 for r in nn)

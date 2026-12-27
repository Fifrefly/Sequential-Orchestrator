import numpy as np
import pytest

from orchestrator.analysis import c3_five_expert as c3
from orchestrator.analysis import c3_reliability_shift as shift


def test_reliability_shift_changes_only_two_accuracy_columns():
    np.testing.assert_array_equal(
        np.array(shift.TARGET) - np.array(c3.ACCURACY),
        np.tile([0, 0, 0, 10, -10], (len(c3.REGIME_WEIGHTS), 1)),
    )
    source, target = (shift.worlds(profile) for profile in shift.PROFILES.values())
    assert source.keys() == target.keys()
    assert len(source) == 192
    assert all(p > 0 for p in (*source.values(), *target.values()))
    assert shift.overlap(source, target)["overlap_num"] * 5 >= c3.DENOMINATOR * 4


@pytest.mark.parametrize("budget", [0, 1, *shift.BUDGETS])
def test_exact_optima_replay_independently_for_both_profiles(budget):
    for name, profile in shift.PROFILES.items():
        worlds = shift.worlds(profile)
        optimum, policy = shift.exact(budget, profile)
        result, visits = shift.replay(budget, policy, worlds)
        assert optimum == result["wins"] >= shift.best_open_loop(budget, worlds)
        assert result["peak_calls"] <= c3.CALL_CAP
        assert result["bits_num"] <= budget * c3.DENOMINATOR
        assert visits[()] == c3.DENOMINATOR
        assert sum(visits.values()) == c3.DENOMINATOR + result["calls_num"]
        if name == "source":
            assert optimum == c3.exact(budget)[0]
    if budget == 0:
        assert optimum * 2 == c3.DENOMINATOR
    elif budget == 1:
        # The profiles differ only for experts costing more than one bit.
        assert optimum == c3.exact(1)[0]


def test_fixed_transfer_distinguishes_raw_accuracy_drop_and_oracle_gap():
    budget = shift.PRIMARY
    weights = {p: shift.worlds(profile) for p, profile in shift.PROFILES.items()}
    optima = {
        p: shift.exact(budget, profile)[0] for p, profile in shift.PROFILES.items()
    }
    _, source_policy = c3.exact(budget)
    _, target_policy = shift.exact(budget, shift.TARGET)
    transferred = shift.metric_row(source_policy, budget, weights, optima, {})
    informed = shift.metric_row(target_policy, budget, weights, optima, {})
    assert transferred["source_gap_num"] == informed["target_gap_num"] == 0
    assert transferred["target_gap_num"] > 0
    assert (
        transferred["accuracy_drop_num"] - transferred["gap_increase_num"]
        == optima["source"] - optima["target"]
    )
    assert transferred["target_supported_decision_fraction"] == 0
    assert (
        transferred["target_unsupported_decisions_num"]
        == c3.DENOMINATOR + transferred["target_calls_num"]
    )


def test_replay_rejects_illegal_calls():
    weights = shift.worlds(shift.TARGET)
    with pytest.raises(ValueError, match="illegal action"):
        shift.replay(1, lambda _: 4, weights)
    with pytest.raises(ValueError, match="illegal action"):
        shift.replay(5, lambda _: 0, weights)
    with pytest.raises(ValueError, match="illegal action"):
        shift.replay(8, lambda h: len(h), weights)

"""Replay blocks preserve block sums, not individual minibatch sums."""

from fractions import Fraction

import numpy as np
import pytest

from orchestrator.analysis.c2_replay_blocks import audit_block, prepare_block


def replay_fixture():
    log = np.array([
        [0, 0, 0, 0, 1, 1, 0],
        [4, 4, 5, 5, 4, 4, 1],
        [0, 1, 0, 1, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 1],
        [1, 1, 1, 1, 1, 1, 0],
    ])
    draws = np.array([
        [0, 0, 2, 5, 6],
        [1, 0, 3, 4, 6],
        [1, 1, 3, 4, 6],
        [1, 0, 3, 5, 6],
    ])
    return log, draws


def test_uses_occurrences_and_distinct_action_specific_block_means():
    log, draws = replay_fixture()
    blocks = [draws[:2], draws[2:]]
    expected_p = [[Fraction(1, 4), Fraction(1, 2), Fraction(1, 2)],
                  [Fraction(3, 4), Fraction(1), Fraction(1, 2)]]
    for block, ps in zip(blocks, expected_p, strict=True):
        s, a, r, _, end = log[:, block]
        result = prepare_block(log, block, n=2)
        for alpha, y in result.items():
            np.testing.assert_array_equal(y[~end.astype(bool)], r[~end.astype(bool)])
            for (state, action), p in zip([(0, 4), (0, 5), (1, 4)], ps, strict=True):
                rows = (s == state) & (a == action)
                expected = [p + Fraction(alpha) * (int(raw) - p) for raw in r[rows]]
                assert sum(expected) == r[rows].sum()
                np.testing.assert_array_equal(y[rows], list(map(float, expected)))
        audit = audit_block(log, block, result)
        assert all(row["exact_rational_group_sums_and_variances"] for row in audit)
        assert audit[0]["terminal_occurrences"] == 8
        assert audit[0]["distinct_terminal_log_rows"] < 8
        assert audit[0]["minibatch_pair_sums_changed_vs_raw"] > 0
        for row in audit:
            for metric in ("weighted_conditional_terminal_variance",
                           "mean_squared_minibatch_pair_residual_sum"):
                assert row[metric] == pytest.approx(row["alpha"]**2 * audit[2][metric])
    np.testing.assert_array_equal(prepare_block(log, blocks[0], n=2)[1], log[2, blocks[0]])


def test_independent_audit_detects_wrong_occurrence_targets():
    log, draws = replay_fixture()
    block = draws[:2]
    result = prepare_block(log, block, n=2)
    result[0][0, 0] += .125
    with pytest.raises(AssertionError):
        audit_block(log, block, result)

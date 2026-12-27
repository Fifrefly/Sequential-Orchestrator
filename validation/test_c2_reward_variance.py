"""Checks for the fixed-log terminal reward dose pilot."""

import numpy as np
import pytest

from orchestrator.analysis import CASES
from orchestrator.analysis.attribution import environment
from orchestrator.analysis.c2_reward_variance import (
    ALPHAS,
    moment_audit,
    training_target,
)
from orchestrator.analysis.p1_learning import init
from orchestrator.analysis.r2_learning import PROTOCOLS, full_target
from orchestrator.learning.matched import sample_log


@pytest.fixture(params=CASES)
def replay(request):
    model = environment(request.param)
    bank = model.bank
    pool = np.random.default_rng(1000).choice(len(bank.y), 4000, p=bank.w)
    log = sample_log(
        bank, model.legal, model.next, pool, np.random.default_rng(2500), 16
    )
    return model, log


def test_terminal_doses_preserve_sampled_continuation_and_plain_ddqn(replay):
    model, log = replay
    w, target, _, _ = init(0, 48)
    s, a, reward, _, end = log
    done = end.astype(bool)
    assert done.any() and (~done).any()
    mean = model.q[s[done], a[done]]
    baseline = full_target(w, target, model, log, None, None, PROTOCOLS["ddqn48"])
    for alpha in ALPHAS:
        actual = training_target(w, target, model, log, alpha)
        assert actual.dtype == baseline.dtype
        np.testing.assert_array_equal(actual[~done], baseline[~done])
        np.testing.assert_allclose(
            actual[done], mean + alpha * (reward[done] - mean), atol=1e-15, rtol=0
        )
    np.testing.assert_array_equal(training_target(w, target, model, log, 1), baseline)
    np.testing.assert_array_equal(
        training_target(w, target, model, log, 0),
        full_target(w, target, model, log, None, None, PROTOCOLS["true-terminal"]),
    )


def test_simulator_moments_and_fixed_log_variance_scaling(replay):
    model, log = replay
    audits = {a: moment_audit(model, log, a) for a in ALPHAS}
    raw_variance = audits[1]["log_replay_weighted_conditional_variance"]
    full_shift = audits[0]["log_replay_weighted_abs_mean_shift_from_sample"]
    assert raw_variance > 0
    assert full_shift > 0
    for alpha, audit in audits.items():
        for field in (
            "simulator_max_mean_error",
            "simulator_max_variance_error",
            "log_max_mean_formula_error",
            "log_max_variance_formula_error",
        ):
            assert audit[field] < 1e-12
        assert audit["log_replay_weighted_conditional_variance"] == pytest.approx(
            alpha**2 * raw_variance, abs=1e-12
        )
        assert audit["log_replay_weighted_abs_mean_shift_from_sample"] == pytest.approx(
            (1 - alpha) * full_shift, abs=1e-12
        )

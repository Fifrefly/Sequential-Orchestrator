"""Independent checks for the round-two fixed-replay controls."""

import numpy as np
import pytest

from orchestrator.analysis import CASES
from orchestrator.analysis.attribution import environment
from orchestrator.analysis.c2_round2 import (
    ALPHAS,
    DOSE,
    LANES,
    centered_terminal,
    draw_audit,
    pooled_terminal,
    trajectories,
)
from orchestrator.analysis.r2_learning import Observed
from orchestrator.learning.matched import sample_log


@pytest.mark.parametrize("case", CASES)
def test_boundaries_match_sampler_with_explicit_episode_ids(case):
    model = environment(case)
    bank = model.bank
    pool = np.random.default_rng(19).choice(len(bank.y), 400, p=bank.w)
    steps = 17
    log = sample_log(bank, model.legal, model.next, pool, np.random.default_rng(20), steps)
    rng = np.random.default_rng(20)
    items = rng.choice(pool, LANES)
    ids = np.arange(LANES)
    states = np.zeros(LANES, dtype=int)
    expected_ids, expected_log = [], []
    for t in range(steps):
        scores = rng.random((LANES, 6))
        restarts = []
        for lane in range(LANES):
            state, item = states[lane], items[lane]
            legal = np.flatnonzero(model.legal[state])
            action = legal[np.argmax(scores[lane, legal])]
            stop = action >= 4
            reward = int(stop and bank.y[item] == action - 4)
            nxt = model.next[state, item, action]
            expected_ids.append(ids[lane])
            expected_log.append((state, action, reward, nxt, stop))
            states[lane] = nxt
            if stop:
                restarts.append(lane)
                ids[lane] = (t + 1) * LANES + lane
        items[restarts] = rng.choice(pool, len(restarts))
    np.testing.assert_array_equal(log, np.array(expected_log).T)
    actual, audit = trajectories(log)
    np.testing.assert_array_equal(actual, expected_ids)
    ending = log[4, -LANES:].astype(bool)
    assert ending.any() and (~ending).any()
    assert audit["final_batch_terminals"] == ending.sum()
    assert audit["right_clipped_trajectories"] == (~ending).sum()
    assert audit["right_clipped_rows"] == np.isin(actual, actual[-LANES:][~ending]).sum()


def test_centered_population_moments_and_nonidentical_realized_draw_means():
    s = np.zeros(8, dtype=int)
    a = np.repeat([4, 5], 4)
    r = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    doses, _, p = centered_terminal(s, a, r, n=1)
    sampled = np.array([3, 3, 3, 4, 4, 0])
    draws = draw_audit(s[sampled], a[sampled], r[sampled], p,
                       {name: vals[sampled] for name, vals in doses.items()})
    for alpha, row in zip(ALPHAS, draws, strict=True):
        for action in [4, 5]:
            group = a == action
            adjusted = doses[DOSE[alpha]][group]
            assert adjusted.mean() == r[group].mean()
            assert adjusted.var() == alpha**2 * r[group].var()
        assert row["drawn_weighted_abs_shift_from_raw"] == pytest.approx((1 - alpha) * 7 / 12)
    assert doses["raw"] is r


def test_crossfit_refits_without_fold_and_backs_off_without_own_label():
    s = np.array([0, 0, 1, 0, 0, 2, 2])
    a = np.array([4, 5, 5, 4, 5, 4, 5])
    r = np.array([0, 0, 1, 1, 1, 1, 0])
    fold = np.array([0, 0, 0, 1, 1, 2, 2], dtype=np.int8)
    (same, crossfit, _), support = pooled_terminal(s, a, r, fold, n=201)
    obs = Observed(3)
    obs.add(np.array([s, a, r, np.zeros(len(s), int), np.ones(len(s), int)]))
    np.testing.assert_array_equal(same, obs.terminal(s, a))
    labels = np.where(a == 5, r, 1 - r)
    for i in range(len(r)):
        other_fold = fold != fold[i]
        matching = other_fold & (s == s[i])
        p = labels[matching].mean() if matching.any() else labels[other_fold].mean()
        assert support[i] == matching.sum()
        assert crossfit[i] == (p if a[i] == 5 else 1 - p)
    for f in np.unique(fold):
        in_fold = fold == f
        changed = np.where(in_fold, 1 - r, r)
        (_, after, _), _ = pooled_terminal(s, a, changed, fold, n=201)
        np.testing.assert_array_equal(after[in_fold], crossfit[in_fold])
    (_, fallback, _), sup = pooled_terminal(s, a, r, np.zeros_like(fold), n=201)
    np.testing.assert_array_equal(fallback, .5)
    np.testing.assert_array_equal(sup, 0)

"""V4 theory, LP certificates, attribution and restricted-feature checks."""

from dataclasses import replace

import numpy as np
import pytest

from v3.core import Budget, fit, world
from v4 import CASES, OUTPUT, feedback
from v4.frontier import Frontier, matched
from v4.theory import gain, local_value, Oracle, PARTS
from v4.verify import verify


def test_corrections_are_paired_and_weighted():
    fix, harm, net = gain([0, 1, 1], [1, 0, 1], weights=[3, 1, 6], cost=[0, 0, 0.1])
    assert (fix, harm, net) == pytest.approx((0.3, 0.1, 0.14))
    with pytest.raises(ValueError):
        gain([1], [1, 1])
    with pytest.raises(ValueError):
        gain([1], [0], [0])


def test_locking_uses_context_and_both_can_stop():
    rewards = [[0.20, 0.02], [0.01, 0.25], [-1, -1]]
    out = local_value(rewards, [1, 1, 1], [0, 0, 0])
    assert out["feedback_value"] == pytest.approx(0.06)
    assert local_value(rewards, [1, 1, 1], [0, 1, 0])["feedback_value"] == pytest.approx(0)
    assert local_value([[0.1, 0.1], [0.1, 0]], [1, 2], [0, 0])[
        "feedback_value"
    ] == pytest.approx(0)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("price", [(0.0, 0.0), (0.01, 0.02)])
def test_bellman_gap_for_locked_and_arbitrary_actions(case, price):
    p, q = CASES[case]
    bank = world(q, p)
    model = Oracle(bank, price=price)
    locked = fit(bank, Budget(), 2, price)
    stats, _ = model.losses(model.tree_actions(locked))
    assert stats["value"] == pytest.approx(locked.stats[0] - np.dot(locked.stats[1:], price))
    rng = np.random.default_rng(37)
    for _ in range(12):
        policy = np.where(model.legal, rng.random(model.legal.shape), -1).argmax(1)
        result, nodes = model.losses(policy)
        assert min(result[k] for k in PARTS) >= -1e-12
        assert sum(result[k] for k in PARTS) == pytest.approx(result["loss"], abs=1e-12)
        assert sum(t["mass"] * (t["value"] - t["chosen"]) for t in nodes) == pytest.approx(
            result["loss"]
        )


def test_invalid_actions_rejected_and_free_stopping():
    model = Oracle(world(0.95, 0.65), Budget(c=0, m=0))
    assert model.v[0] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="illegal"):
        model.losses(np.array([1]))
    with pytest.raises(ValueError, match="negative"):
        Frontier(model.bank, 3).solve(-1, 1)


def test_equal_calls_and_matched_cap_certificate():
    bank = world(0.95, 0.65)
    locked, adaptive = [matched(bank, f) for f in (False, True)]
    for k in ("compute", "communication", "continue_rate"):
        assert locked[k] == pytest.approx(adaptive[k])
    assert adaptive["accuracy"] - locked["accuracy"] == pytest.approx(0.0765)
    caps = fit(bank, Budget(), 2).stats[1:]
    sol, columns = Frontier(bank, 3).solve(*caps)
    assert sol["accuracy"] >= 0.8816
    # Independent witness: A only versus complete S3. Weight solves the compute cap.
    alpha = (caps[0] - 2) / (13 / 3 - 2)
    assert sol["accuracy"] == pytest.approx(0.72 + 0.22 * alpha)
    assert sol["communication"] < caps[1] and abs(sol["gap"]) < 1e-9
    assert sum(c[0] for c in columns) == pytest.approx(1)


def test_feedback_routing_cannot_observe_hidden_predictions_or_labels():
    r = feedback.reviews()
    train, val, data = r["route"], r["valid"], r["test"]
    fitted = feedback.freeze(train, val, "reviews")
    alt = replace(data, gold=1 - data.gold)
    _, original, _ = feedback.evaluate(data, fitted, "reviews", "reviews")
    _, changed, _ = feedback.evaluate(alt, fitted, "reviews", "reviews")
    assert [(x["score"], x["choose_left"]) for x in original] == [
        (x["score"], x["choose_left"]) for x in changed
    ]
    for j in range(3):
        others = [i for i in range(3) if i != j]
        answers, meta = data.answers.copy(), data.meta.copy()
        answers[:, others] = 1 - answers[:, others]
        meta[:, others] = 1 - meta[:, others]
        hidden = replace(data, answers=answers, meta=meta)
        for f in range(3):
            np.testing.assert_array_equal(data.route(j, f), hidden.route(j, f))


def test_feedback_crossfit_excludes_own_label():
    train = feedback.reviews()["route"]
    before = feedback.cross_fit(train)
    y = train.gold.copy()
    y[0] = 1 - y[0]
    after = feedback.cross_fit(replace(train, gold=y))
    for key, pred in before.items():
        assert pred[0] != after[key][0]  # binary gold flipped, predicted answer unchanged


def test_all_four_recorded_suites():
    verify(OUTPUT)

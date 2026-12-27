from fractions import Fraction as F
from types import SimpleNamespace

import numpy as np
import pytest

from orchestrator.analysis.p0_communication import DECISION, FULL, joint
from orchestrator.analysis.p1_encoding import solve
from orchestrator.analysis.p1_learning import empirical, histogram, oracle_successors
from orchestrator.analysis.attribution import environment
from orchestrator.benchmarks.p1_baselines import serve
from orchestrator.benchmarks.p1_costs import ledger


@pytest.mark.parametrize(("p", "q", "expected"), [(F(9, 10), F(1, 2), F(139, 150)),
                                                  (F(1, 2), F(1), F(143, 150))])
def test_fixed_two_bits_preserve_the_full_value(p, q, expected):
    raw = joint(p=p, q=q)
    assert solve(raw, DECISION, 5, 4, 2) == solve(raw, FULL, 5, 5, 3) == expected


def test_empirical_dp_uses_forward_counts_and_observed_terminal_labels():
    model = SimpleNamespace(hist=[(), ((0, 0),)], legal=np.array(
        [[1, 0, 0, 0, 1, 1], [0, 0, 0, 0, 1, 1]], dtype=bool))
    log = np.array([
        [0, 0, 0, 1, 1],  # history
        [0, 4, 5, 4, 5],  # call D or predict
        [0, 1, 1, 0, 1],  # observed reward
        [1, 0, 0, 0, 0],  # successor (dummy on stop)
        [0, 1, 1, 1, 1],  # terminal flag
    ])
    q = empirical(model, *histogram(log, model))
    np.testing.assert_array_equal(q[0, [0, 4, 5]], [1., .5, .5])
    np.testing.assert_array_equal(q[1, 4:], [0., 1.])
    assert q[0, 1] == -np.inf


def test_oracle_transitions_recover_the_root_expected_value():
    model = environment("high")
    states, weights = oracle_successors(model)
    assert np.isclose((model.v[states[0, 0]] * weights[0, 0]).sum(), .94)


def test_confidence_cascade_pays_only_for_the_required_calls():
    spec = {"method": "confidence-cascade", "order": "CA", "threshold": .75}
    called = []

    def fetch(role):
        called.append(role)
        return dict(answer=role, confidence=confidence if role == "C" else .95,
                    input_tokens=10, output_tokens=2, seconds=1.)

    confidence = .9
    first = serve(spec, {"stem": "test"}, fetch)
    assert called == ["C"] and first["answer"] == "C" and first["compute"] == 4
    confidence = .6
    called.clear()
    second = serve(spec, {"stem": "test"}, fetch)
    assert called == ["C", "A"] and second["answer"] == "A" and second["compute"] == 9


def test_cost_ledger_uses_exact_paid_roles_and_rejects_mismatched_measurements():
    record = dict(role="A", answer="A", confidence=.9, input_tokens=10, output_tokens=2,
                  seconds=.2, peak_bytes=2**30)
    records = {"A": {"example": record}}
    row = dict(uid="example", budget="main", path="DA", compute=6, wire_bytes=27,
               correct=1, input_tokens=10, output_tokens=2, seconds=.2, structured="True")
    result = ledger(row, records)
    assert result["prefill_proxy_g"] == 80 and result["decode_proxy_g"] == 16
    assert result["dense_proxy_g"] == 96 and result["max_call_peak_gib"] == 1
    with pytest.raises(AssertionError):
        ledger(dict(row, output_tokens=3), records)
    with pytest.raises(AssertionError):
        ledger(dict(row, wire_bytes=26), records)
    assert ledger(dict(row, structured="False", wire_bytes=15), records)["wire_bytes"] == 15

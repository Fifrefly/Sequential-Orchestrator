import json
from fractions import Fraction as F
from shutil import copyfile
from types import SimpleNamespace

import numpy as np
import pytest

from orchestrator import RESULTS
from orchestrator.analysis.p0_communication import DECISION, joint, partitions
from orchestrator.analysis.p1_encoding import alphabet_optima, minimum_requirements
from orchestrator.analysis.r2_fixed_encoding import replay_exact, setup, witnesses
from orchestrator.analysis.r2_learning import Observed, PROTOCOLS, full_target
from orchestrator.benchmarks.answer_order import ORDERS
from orchestrator.benchmarks.p1_baselines import repeated_gsm
from orchestrator.benchmarks.r2_digits import read_frozen, run_split
from orchestrator.benchmarks.p0_digits import data


@pytest.mark.parametrize(("p", "q", "accuracy"), [
    ("0.8", "1", F(68, 75)), ("0.9", "0.95", F(139, 150)),
    ("0.9", "1", F(93, 100)), ("0.95", "1", F(113, 120)),
])
def test_three_symbols_suffice_even_when_four_symbols_are_better(p, q, accuracy):
    maps = tuple(partitions(6, 6))
    by_cap = {m: alphabet_optima(joint(p=F(p), q=F(q)), maps, m) for m in (4, 5)}
    for optima in by_cap.values():
        assert optima[4][0] > optima[3][0] == accuracy > F(9, 10)
        assert max(optima[k][0] for k in (1, 2)) <= F(9, 10)
    output = minimum_requirements(by_cap, F(9, 10), strict=True)
    assert output["min_symbols_M4"] == output["min_symbols_M5"] == 3


def test_terminal_pool_and_transitions_only_use_observed_prefix():
    s = Observed(3)
    s.add(np.array([[0, 0], [1, 4], [0, 1], [1, 0], [0, 1]]))
    np.testing.assert_array_equal(s.terminal(np.array([0, 0]), np.array([4, 5])), [1, 0])
    with pytest.raises(ValueError, match="observed prefix"):
        s.terminal(np.array([1]), np.array([5]))
    np.testing.assert_array_equal(s.continuation([0], [1], [0, .25, .75]), [.25])
    s.add(np.array([[0, 0], [1, 5], [0, 1], [2, 0], [0, 1]]))
    np.testing.assert_array_equal(s.terminal(np.array([0, 0]), np.array([4, 5])), [.5, .5])
    np.testing.assert_array_equal(s.continuation([0], [1], [0, .25, .75]), [.5])


def test_terminal_and_successor_replacements_are_separate_with_double_q_masking():
    x = np.eye(3)
    legal = np.ones((3, 6), dtype=bool)
    legal[1:, 1] = False
    online_z, target_z, q = (np.zeros((3, 6)) for _ in range(3))
    online_z[1:, 1] = 10
    online_z[1, 4], online_z[2, 5] = 2, 2
    target_z[1, 4], target_z[2, 5], target_z[1:, 0] = .25, .75, 10
    q[0, 4] = .2
    model = SimpleNamespace(x=x, legal=legal, q=q)
    w, target = ([x, np.zeros(3), z, np.zeros(6)] for z in (online_z, target_z))
    dest, probs = np.zeros((3, 6, 2), dtype=int), np.zeros((3, 6, 2))
    dest[0, 1], probs[0, 1] = [1, 2], [.5, .5]
    observed = Observed(3)
    observed.add(np.array([[0]*6, [1, 1, 1, 1, 4, 5], [0, 0, 0, 0, 1, 1],
                           [1, 2, 2, 2, 0, 0], [0, 0, 0, 0, 1, 1]]))
    samples = np.array([[0, 0], [1, 4], [0, 1], [1, 0], [0, 1]])
    expected = [[.25, 1], [.5, 1], [.25, .2], [.25, .5], [.625, .5], [.5, .2]]
    for protocol, target_y in zip(PROTOCOLS.values(), expected, strict=True):
        np.testing.assert_allclose(
            full_target(w, target, model, samples, observed, (dest, probs), protocol), target_y)


def test_fixed_bit_witnesses_replay_at_their_exact_means():
    budget, raw, _ = setup(DECISION)
    trees = witnesses()
    stats = {name: replay_exact(tree, raw, budget) for name, tree in trees.items()}
    assert stats == {"adaptive": (F(47, 50), F(13, 3), F(11, 3)),
                     "guess": (F(1, 2), 0, 0), "B_only": (F(41, 60), 2, 1)}
    with pytest.raises(ValueError, match="infeasible"):
        replay_exact(trees["adaptive"], raw, setup(tuple(range(6)))[0])


def test_digits_original_includes_stronger_post_hoc_controls():
    x, y, ids, split = data()
    frozen = read_frozen(RESULTS / "p0" / "digits-frozen.json", x, y, ids, split)
    out, gold = run_split(x, y, split, frozen)
    assert {k: int((v[0] == gold).sum()) for k, v in out.items() if k in (
        "S2", "S3", "hint-only-no-D", "full-multiclass-svm", "free-S3-M3",
    )} == {"S2": 316, "S3": 332, "hint-only-no-D": 333, "full-multiclass-svm": 341,
           "free-S3-M3": 333}
    pred, path, compute, bits, _ = out["hint-only-no-D"]
    np.testing.assert_array_equal(pred, out["hint-no-D"][0])
    assert set(path) == {"AB", "AC"} and np.all(compute == 4) and np.all(bits == 2)


def test_gsm_repeat_rejects_missing_eligible_handoff(tmp_path):
    source = RESULTS / "benchmarks" / "gsm-a40"
    for name in ("gsm-manifest.json", "test-A.jsonl"):
        copyfile(source / name, tmp_path / name)
    rows = (source / "test-C.jsonl").read_text().splitlines()
    i = next(i for i, line in enumerate(rows) if json.loads(line)["order"] == ORDERS[1])
    (tmp_path / "test-C.jsonl").write_text("\n".join(rows[:i] + rows[i+1:]) + "\n")
    with pytest.raises(AssertionError):
        repeated_gsm(tmp_path, tmp_path)

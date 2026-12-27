import json
from fractions import Fraction as F

import pytest

from orchestrator.analysis.b1_bit_frontiers import ACCURACY, Oracle, dot, frontier
from orchestrator.analysis.b1_prefix_pilot import codebook
from orchestrator.analysis.b1_variable_payload import PrefixOracle, huffman_lengths, marginal, replay, run
from orchestrator.analysis.p0_communication import DECISION, FULL, TARGET, joint
from orchestrator.analysis.r2_fixed_encoding import witnesses


def test_call_checks_all_reachable_words_before_debit():
    words = codebook((2, 2, 2, 3, 4, 4))
    stop = dict(predict=0)
    a = dict(call=1, observed={0: stop})
    b = dict(call=2, observed={0: a})
    tree = dict(call=0, observed={0: b, 1: stop})
    rows = {(0, 0, 0, 0, 0): F(1, 2), (0, 1, 4, 0, 0): F(1, 2)}
    assert replay(tree, rows, words) == ((F(1), F(3), F(5, 2)), [5, 4, 3])
    rows = {(0, 0, 0, 0, 0): F(1, 3), (0, 1, 4, 0, 0): F(1, 3),
            (0, 0, 4, 0, 0): F(1, 3)}
    with pytest.raises(ValueError, match="before observing"):
        replay(tree, rows, words)
    a["observed"][4] = stop
    with pytest.raises(ValueError, match="before observing"):
        replay(tree, rows, words)


def test_actual_lengths_change_next_call_feasibility():
    stop = dict(predict=0)
    b = dict(call=2, observed={0: stop})
    a = dict(call=1, observed={0: b, 4: stop})
    tree = dict(call=0, observed={0: a})
    rows = {(0, 0, 0, 0, 0): F(1, 2), (0, 0, 4, 0, 0): F(1, 2)}
    words = codebook((2, 2, 2, 3, 4, 4))
    assert replay(tree, rows, words) == ((F(1), F(4), F(9, 2)), [5, 5, 3])
    a["observed"][4] = b
    with pytest.raises(ValueError, match="before observing"):
        replay(tree, rows, words)


def test_exact_huffman_ties_and_static_width_equivalence():
    weights = marginal(joint(FULL), 6)
    assert weights == (F(1, 6), F(1, 6), F(127, 600), F(127, 600), F(73, 600), F(73, 600))
    assert huffman_lengths(weights) == huffman_lengths(weights, all_ties=True) == [(3, 3, 2, 2, 3, 3)]
    equal = (F(1, 3),) * 3
    assert huffman_lengths(equal) == [(2, 2, 1)]
    assert huffman_lengths(equal, all_ties=True) == [(1, 2, 2), (2, 1, 2), (2, 2, 1)]
    for mapping, lengths in ((FULL, (3,) * 6), (DECISION, (2,) * 4)):
        prefix = PrefixOracle(mapping, codebook(lengths))
        static = Oracle(mapping, 3, 5)
        assert [p.stats for p in frontier(prefix, TARGET)[0]] == [p.stats for p in frontier(static, TARGET)[0]]
        for n in (ACCURACY, (F(100, 7), 0, -1), (F(325, 33), -1, 0)):
            assert dot(prefix.solve(n).stats, n) == dot(static.solve(n).stats, n)


def test_bounded_search_certifies_the_pilot_and_retains_ties(tmp_path):
    out = tmp_path / "variable"
    run(out)
    data = json.loads((out / "variable-payload-certificates.json").read_text())
    assert len(data["codes"]) == 15
    assert data["codes"]["lossless_huffman"]["unconditional_mean_A_bits"] == "773/300"
    best = data["family_selections"]
    assert best["min_bits/4"]["decision"] == dict(minimum="14669/4620", codes=["decision/3312"])
    assert best["min_bits/4"]["lossless_huffman"]["minimum"] == "2467/660"
    assert best["min_compute/4"]["lossless_huffman"]["minimum"] == "43/11"
    assert best["min_compute/4"]["lossless_fixed_3"]["minimum"] is None
    assert best["min_compute/4"]["decision"]["minimum"] == "130/33"
    assert len(best["min_compute/4"]["decision"]["codes"]) == 13
    certs = data["cap_certificates"]
    assert certs["min_compute/4"]["lossless_fixed_3"]["max_accuracy"]["stats"][0] == "67/75"
    assert certs["min_compute/4"]["lossless_huffman"]["witness"]["stats"] == [
        "9/10", "43/11", "13003/3300",
    ]
    witness = certs["min_bits/4"]["decision/3312"]["witness"]
    assert witness["stats"] == ["9/10", "131/33", "14669/4620"]
    pilot_trees = witnesses()
    assert {tuple(replay(t, joint(DECISION), ("110", "111", "0", "10"))[0])
            for t in (pilot_trees["adaptive"], pilot_trees["B_only"])} == {
                tuple(map(F, col["stats"])) for col in witness["mixture"]}

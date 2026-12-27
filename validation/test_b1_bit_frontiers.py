import csv
import json
from fractions import Fraction as F

from orchestrator.analysis.b1_bit_frontiers import (
    ACCURACY, TARGETS, Oracle, Point, capped_accuracy, dot, envelope, evaluate, frontier, run,
)
from orchestrator.analysis.b1_prefix_pilot import run as prefix_run
from orchestrator.analysis.p0_communication import DECISION, FULL
from orchestrator.analysis.r2_fixed_encoding import replay_exact


def calls(node):
    if "call" not in node:
        return [()]
    return [(node["call"], *path) for child in node["observed"].values()
            for path in calls(child)]


def test_five_bit_lossless_comparison():
    lossless = Oracle(FULL, 3, 5)
    points, _, (m_bound, c_bound) = frontier(lossless, F(9, 10))
    assert [p.stats for p in points] == [
        (F(9, 10), F(131, 33), F(86, 21)), (F(9, 10), F(43, 11), F(48, 11))]
    assert (m_bound, c_bound) == (
        ((F(100, 7), 0, -1), F(184, 21)), ((F(350, 33), -1, 0), F(62, 11)))
    assert evaluate(points, 1, F(4)) is None
    assert evaluate(points, 1, F(86, 21)) == F(131, 33)
    assert evaluate(points, 1, F(86, 21) - F(1, 10_000)) is None
    point, bound = capped_accuracy(lossless, 2, F(4))
    assert point.stats == (F(67, 75), F(43, 11), F(4))
    assert bound == ((1, 0, -F(7, 100)), F(46, 75))
    assert all(replay_exact(col.tree, lossless.raw, lossless.budget) == col.stats
               for _, col in point.mixture)


def test_s2_lock_and_physical_width():
    target = TARGETS[0]
    for enc, expected_m in ((FULL, F(1327, 300)), ((0, 1, 2, 2, 0, 1), F(1027, 300))):
        oracle = Oracle(enc, 2, 5)
        points, _, _ = frontier(oracle, target)
        assert [point.stats for point in points] == [(target, F(577, 150), expected_m)]
        for _, col in points[0].mixture:
            assert replay_exact(col.tree, oracle.raw, oracle.budget) == col.stats
            starts = col.tree["observed"].values() if col.tree.get("call") == 0 else (col.tree,)
            for start in starts:
                paths = calls(start)
                longest = max(paths, key=len)
                assert all(longest[:len(path)] == path for path in paths)
    assert Oracle(DECISION, 2, 5).solve(ACCURACY).stats[0] == F(43, 50)


def test_envelope_cannot_mix_encoders():
    fronts = {"a": [Point((F(9, 10), F(5), F(1)), ())],
              "b": [Point((F(9, 10), F(2), F(4)), ())]}
    result = envelope(fronts, 1, 5)
    assert result["open_segments"] == [
        dict(open_lo="1", open_hi="4", encoder="a", slope="0", intercept="5"),
        dict(open_lo="4", open_hi="5", encoder="b", slope="0", intercept="2"),
    ]
    assert result["knot_values"][1] == dict(cap="4", minimum="2", encoder="b")


def test_full_run_serializes_exact_certificates(tmp_path):
    out = tmp_path / "b1"
    run(out)
    with (out / "fixed-frontier.csv").open() as handle:
        records = list(csv.DictReader(handle))
    certs = json.loads((out / "fixed-certificates.json").read_text())
    assert len(records) == 2 * 4 * 203 and certs["encoders"] == 203
    assert len(certs["hard_accuracy_support"]) == 2 * 203
    assert len(certs["certificates"]) == 66
    for row in records:
        target, ceiling = F(row["target"]), F(row["hard_accuracy"])
        key = f"S{row['level']}/{target}/{row['encoder']}"
        assert (key in certs["certificates"]) == (target <= ceiling)
        if target > ceiling:
            continue
        cert = certs["certificates"][key]
        vertices = [tuple(map(F, v["stats"])) for v in cert["vertices"]]
        assert len(cert["edge_support"]) == len(vertices) - 1
        for i, bound in enumerate(cert["edge_support"]):
            assert all(dot(tuple(map(F, bound["normal"])), vertex) == F(bound["upper"])
                       for vertex in vertices[i:i+2])
    at_90 = [r for r in records if r["level"] == "3" and r["target"] == "9/10"]
    assert min(F(r["min_compute"]) for r in at_90 if r["min_compute"]) == F(43, 11)
    assert min(F(r["min_compute_at_m4"]) for r in at_90 if r["min_compute_at_m4"]) == F(130, 33)
    assert min(F(r["min_communication_at_c4"]) for r in at_90 if r["min_communication_at_c4"]) == F(751, 231)


def test_prefix_pilot(tmp_path):
    out = tmp_path / "prefix"
    prefix_run(out)
    best = json.loads((out / "prefix-pilot.json").read_text())["best"]
    assert best["words"] == ["110", "111", "0", "10"]
    assert best["hard_bits_used"] == 4
    assert best["adaptive"] == ["47/50", "13/3", "1073/300"]
    assert best["mixed_at_90"] == ["9/10", "131/33", "14669/4620"]

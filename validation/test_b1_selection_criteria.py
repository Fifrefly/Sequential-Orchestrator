import json
from fractions import Fraction as F

import pytest

from orchestrator.analysis.b1_bit_frontiers import run as run_frontiers
from orchestrator.analysis.b1_selection_criteria import clip, priced, run


def test_clipping_interpolates_and_respects_both_caps():
    vertices = [(F(4), F(2)), (F(2), F(4))]
    assert clip(vertices, (F(3), F(3))) == [(F(3), F(3))]
    assert clip(vertices, (F(3), F(5, 2))) == []
    assert clip([(F(4), F(4))], (F(4), F(4))) == [(F(4), F(4))]


def test_price_switch_keeps_identical_and_switch_only_optima():
    points = [(e, F(c), F(m)) for e, c, m in [
        ("a", 2, 4), ("b", 3, 3), ("c", 4, 2), ("d", 4, 2), ("e", 5, 1),
    ]]
    result = priced(points)
    assert [(r["open_lo"], r["open_hi"], r["encoders"]) for r in result["open_intervals"]] == [
        ("0", "1", ["a"]), ("1", None, ["e"]),
    ]
    assert result["switches"][0]["encoders"] == ["a", "b", "c", "d", "e"]
    assert result["switches"][0]["minimum"] == "6"
    tied = priced([("c", F(4), F(2)), ("d", F(4), F(2))])
    assert tied["open_intervals"][0]["encoders"] == ["c", "d"]
    assert tied["switches"] == []


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    folder = tmp_path_factory.mktemp("b1-selection")
    run_frontiers(folder / "source")
    run(folder / "source" / "fixed-certificates.json", folder / "compared")
    return json.loads((folder / "compared" / "selection-criteria.json").read_text())


def test_exact_s3_disagreement_is_not_a_peak_tiebreak(report):
    assert report["peak_accuracy_hard_only"]["S3"] == dict(
        accuracy="47/50", encoders=["012233", "012234", "012344", "012345"])
    criteria = report["target_objectives"]
    primary = criteria["S3/9/10/hard_only"]
    under_c4 = criteria["S3/9/10/mean_compute_at_most_4"]
    assert under_c4["feasible_encoders"] == ["012233", "012234", "012344", "012345"]
    assert len(primary["feasible_encoders"]) == 14
    for objective in ("minimum_bits", "positive_prices"):
        assert under_c4[objective] == primary[objective]
    assert primary["minimum_bits"]["value"] == "751/231"
    assert primary["minimum_bits"]["encoders"] == ["012233"]
    assert [(i["open_lo"], i["open_hi"], i["encoders"])
            for i in primary["positive_prices"]["open_intervals"]] == [
        ("0", "1/34", ["012345"]), ("1/34", "7/19", ["012233"]), ("7/19", None, ["012233"]),
    ]
    cross, interior = primary["positive_prices"]["switches"]
    assert (cross["price"], cross["minimum"], cross["encoders"]) == (
        "1/34", "755/187", ["012233", "012345"])
    assert interior["price"] == "7/19" and interior["encoders"] == ["012233"]
    assert len(interior["vertices"]) == 2
    capped = criteria["S3/9/10/mean_bits_at_most_4"]
    assert "012345" not in capped["feasible_encoders"]
    assert all(i["encoders"] == ["012233"] for i in capped["positive_prices"]["open_intervals"])


def test_s2_ties_and_other_target_caps(report):
    criteria = report["target_objectives"]
    assert len(report["peak_accuracy_hard_only"]["S2"]["encoders"]) == 8
    target = criteria["S2/1727/2000/hard_only"]
    assert target["minimum_bits"]["value"] == "1027/300"
    tied = ["012201", "012203", "012231", "012301"]
    assert target["minimum_bits"]["encoders"] == tied
    assert target["positive_prices"]["open_intervals"][0]["encoders"] == tied
    assert target["positive_prices"]["switches"] == []
    assert criteria["S2/9/10/hard_only"]["positive_prices"] is None
    assert criteria["S3/23/25/mean_compute_at_most_4"]["positive_prices"] is None
    assert criteria["S3/23/25/hard_only"]["positive_prices"]["switches"][0]["price"] == "1/67"
    last = criteria["S3/47/50/hard_only"]
    assert last["minimum_bits"]["value"] == "11/3"
    assert last["positive_prices"]["switches"] == []

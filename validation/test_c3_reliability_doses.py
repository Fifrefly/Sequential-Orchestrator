import csv
from pathlib import Path

import pytest

from orchestrator.analysis import c3_reliability_doses as doses

RUNS = Path(__file__).resolve().parents[1] / "runs"


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_dose_changes_only_the_two_named_experts():
    baseline = doses.profile(0)
    for dose in doses.DOSES:
        for before, after in zip(baseline, doses.profile(dose), strict=True):
            assert after[:3] == before[:3]
            assert after[3] - before[3] == dose
            assert after[4] - before[4] == -dose
            assert all(0 < rate < 100 for rate in after)


def test_archived_and_new_doses_replay_complete_grid(tmp_path):
    out = tmp_path / "replay"
    doses.run(
        RUNS / "two-week-c3-five-expert-main-24",
        RUNS / "two-week-c3-reliability-shift",
        out,
    )
    exact = {int(r["dose_pp"]): r for r in records(out / "exact.csv")}
    assert set(exact) == {-10, -5, 0, 5, 10}
    assert exact[0]["optimum_num"] == exact[0]["fixed_num"] == "169159040000"
    assert exact[10]["optimum_num"] == exact[10]["fixed_num"] == "175842160000"
    assert exact[10]["frozen_source_oracle_num"] == "171012640000"
    assert exact[0]["common_mass_num"] == "200000000000"
    summary = {(r["dose_pp"], r["behavior"]): r for r in records(out / "summary.csv")}
    assert len(summary) == 10
    assert all(int(r["n_seeds"]) == 24 for r in summary.values())
    assert float(
        summary["10", "uniform"]["terminal_excess_target_gap_pp"]
    ) == pytest.approx(0.5102229166666666)
    assert float(
        summary["10", "stop-biased"]["terminal_excess_target_gap_pp"]
    ) == pytest.approx(2.72990375)
    for arm in ("uniform", "stop-biased"):
        assert (
            float(summary["0", arm]["change_from_zero_in_terminal_excess_gap_pp"])
            == 0.0
        )
    rows = records(out / "metrics.csv")
    assert (
        len({(r["dose_pp"], r["seed"], r["behavior"], r["method"]) for r in rows})
        == len(rows)
        == 720
    )

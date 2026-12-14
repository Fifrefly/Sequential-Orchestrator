"""Small checks of the published comparisons, also runnable from the compact archive."""
import csv
from collections import Counter
from pathlib import Path

import pytest

TABLES = Path(__file__).resolve().parents[1]/"results-v2"/"tables"


def read(name):
    with (TABLES/f"{name}.csv").open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def test_adaptive_regions():
    rows = read("adaptation")
    assert Counter(x["region"] for x in rows) == dict(
        L_infeasible=12, adaptation_needed=6, both_win=6, no_win=6)
    for r in rows:
        assert float(r["adapt"]) == pytest.approx(float(r["dp"])-float(r["fixed_early"]))
        assert float(r["lookahead"]) == pytest.approx(float(r["dp"])-float(r["greedy"]))


def test_e6_horizons():
    rows = read("horizons")
    for m, counts in (("3", [0,0,33]), ("5", [51,30,58])):
        sub = [r for r in rows if r["M"]==m]
        assert len(sub) == 99
        assert [sum(float(r[key])>1e-12 for r in sub)
                for key in ("gain_horizon","gain_fourth","gain_verify")] == counts
    r = next(r for r in rows if (r["h"],r["g"],r["M"])==("0.1","0.3","5"))
    assert [float(r[f"H{t}_V1"]) for t in (2,3,4)] == pytest.approx([.8355,.8425375,.8519875])


def test_e7_replication_and_common_prices():
    def index(name):
        return {(r["point"], r["method"], int(r["seed"])):r for r in read(name+"_resources")}
    old, new = index("E5"), index("E7")
    assert (len(old),len(new)) == (55,120)
    for key, r in new.items():
        point, method, seed = key
        if seed<5 and method!="efficient":
            for field in ("checkpoint","accuracy","utility","compute","communication","sample_accuracy"):
                assert old[key][field] == r[field]
        u = float(r["accuracy"])-.01*float(r["compute"])-.02*float(r["communication"])
        assert abs(float(r["utility"])-u) < 1e-12
        if method=="efficient":
            assert new[point,"accuracy",seed]["run_id"] == r["run_id"]
    assert sum(float(new["h010","accuracy",i]["accuracy"])>.85 for i in range(10))==4
    values = {r["method"]:float(r["utility"]) for r in read("E7_common")
              if r["cohort"]=="all" and r["point"]=="default"}
    assert values == pytest.approx(dict(accuracy=.797, efficient=.79977675, utility=.827615))


def test_e8_alignment():
    rows = read("asymmetry")
    assert len(rows) == 36
    for delta, wins in (("0.0",4),("0.025",4),("0.05",6)):
        sub = [x for x in rows if x["delta"]==delta]
        assert len(sub)==12 and sum(float(x["vs_L"])>1e-12 for x in sub)==wins
        for r in sub:
            direct = .75 + float(delta) + (2*float(r["prior"])-1)*float(r["h"])
            assert abs(float(r["single"])-direct) < 1e-12

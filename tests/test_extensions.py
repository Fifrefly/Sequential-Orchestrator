from dataclasses import replace
from io import StringIO
from pathlib import Path

import numpy as np
import pytest

from experiments.analysis import advantages, horizon_rows
from experiments.audit import check_path, check_csv
from experiments.boundaries import price_rows, verify_gain
from experiments.design import Job, jobs, labels
from experiments.learn import efficient_checkpoint
from experiments.model import Config, Protocol, STATES, draw_tasks, prior_mass
from experiments.planner import Planner

BASE = Config.read(Path(__file__).resolve().parents[1]/"configs/base.json")


def test_critical_price():
    for r in price_rows(BASE):
        if r["price"] <= .02:
            assert abs(r["dp"]-r["reliable"]) < 1e-12
        if r["price"] == .0155:
            assert abs(r["gain"]) < 1e-12
        else:
            assert (r["gain"] > 0) == (r["price"] < .0155)


@pytest.mark.parametrize("s", [.5, .75, 14/17-1e-6, 14/17, 14/17+1e-6, .921, 1.])
def test_last_verification(s):
    expected = max(.85*s,.30*(1-s)) + max(.15*s,.70*(1-s))
    assert abs(verify_gain(s)+s-expected) < 1e-12
    assert (verify_gain(s) > 1e-12) == (s < 14/17)
    # One expert followed only by optional verification.
    cfg = replace(BASE, mean=s, specialization=0., enabled=("A","V"), lambda_compute=0., lambda_comm=0.)
    p = Planner(Protocol(cfg))
    assert abs(p.evaluate(p.solve())["accuracy"]-expected) < 1e-12


def test_checkpoint_uses_only_validation_and_cost():
    rows = [dict(accuracy=a, compute=k, communication=m, episodes=t)
            for t,a,k,m in [(1,.80,1,1),(2,.92,4,4),(3,.92,5,3),(4,.92,3,4)]]
    assert efficient_checkpoint(rows) == 2


@pytest.mark.parametrize("offset", [0., .025, .05])
def test_asymmetric_sampler_and_marginals(offset):
    c = replace(BASE, offset=offset)
    y, z, a, b = STATES.T
    mass = prior_mass(c)
    draw = draw_tasks(c, 100000, "asymmetric_test")
    for typ, pa in enumerate((.95+offset,.55+offset)):
        mask = z == typ
        obs = draw[draw["z"]==typ]
        for name, x, target in (("xa",a,pa), ("xb",b,1.5-pa)):
            assert abs(mass[mask & (x==y)].sum()/.5-target) < 1e-12
            assert abs(np.mean(obs[name]==obs["y"])-target) < .01
    with pytest.raises(ValueError):
        replace(BASE, offset=.06)


def test_grid_and_monotonicity_failures():
    j = list(jobs(BASE))
    for key, n in (("E6",2376), ("E7",8), ("E8",36)):
        assert sum(len(labels(x,[key])) for x in j) == n
    with pytest.raises(ValueError):
        list(horizon_rows({(.1,.3,5): {(2,1): .9}}))


def test_independent_audit_detects_invalid_record(monkeypatch):
    graph = Protocol(BASE)
    with pytest.raises(RuntimeError):
        check_path(BASE,replace(graph.states[1],spent_k=0))
    f = Path("summary.csv")
    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: StringIO("cost\n5\n"))
    with pytest.raises(RuntimeError):
        check_csv(f,[dict(cost=4)])


@pytest.mark.parametrize("c,m,gap", [(6,5,0.), (6,3,.045), (4,3,.1085), (4,2,.126), (4,1,0.)])
def test_budget_advantage(c, m, gap):
    cfg = replace(BASE,compute=c,communication=m,lambda_compute=0,lambda_comm=0)
    pl = Planner(Protocol(cfg))
    metrics = {k: dict(exact=pl.evaluate(pl.solve(k))) for k in ("dp","fixed_early","greedy","single")}
    r = advantages(Job("budgets","test",cfg,{}),dict(metrics=metrics))
    assert abs(r["adapt"]-gap) < 1e-12

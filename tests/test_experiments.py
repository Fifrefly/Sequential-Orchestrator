from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from experiments.design import jobs, labels
from experiments.learn import train
from experiments.model import (
    A, B, DH, DL, STOP0, V, Config, Episode, Protocol, STATES, TaskBank, draw_tasks, prior_mass, upper_bound,
)
from experiments.planner import Beliefs, Planner
from experiments.replay import PairedLarge, replay
from routing_check import check


BASE = Config.read(Path(__file__).resolve().parents[1] / "configs/base.json")


@pytest.mark.parametrize("prior,q", [(0.5, 1), (.5, .5), (.65, .8), (.8, .78), (.95, .95)])
def test_closed_form_and_independent_enumerator(prior, q):
    config = replace(BASE, prior=prior, diagnostic_accuracy=1, low_flip=1-q,
                     enabled=("DL", "A", "B"), horizon=2, lambda_compute=0, lambda_comm=0)
    planner = Planner(Protocol(config))
    _, _, fixed, greedy, optimum = check(prior=prior, eta=1-q, mix=config.shared_error)
    for method, expected in (("dp", optimum), ("fixed", fixed), ("fixed_early", fixed), ("greedy", greedy)):
        assert planner.evaluate(planner.solve(method))["accuracy"] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("g,expected", [(0., .873625), (.5, .85), (1., .8575)])
def test_upper_bound_reference(g, expected):
    config = replace(BASE, specialization=.1, shared_error=g)
    assert upper_bound(config) == pytest.approx(expected, abs=1e-12)


def test_observation_posteriors():
    graph = Protocol(BASE)
    beliefs = Beliefs(graph)
    after_d = graph.take(0, DH, 0)
    after_a = graph.take(after_d, A, 1)
    after_v = graph.take(after_a, V, 0)
    assert beliefs.p1[after_d] == .5
    assert beliefs.p1[after_a] == pytest.approx(.921)
    assert beliefs.p1[after_v] == pytest.approx(.921*.15/(.921*.15 + .079*.70))
    a_without_d = graph.take(0, A, 1)
    assert beliefs.p1[graph.take(a_without_d, V, 0)] == pytest.approx(.75*.15/(.75*.15+.25*.70))
    assert all(abs(p.sum()-1) < 1e-12 for p in beliefs.posterior if p is not None)


def test_protocol_budget_and_candidate_constraints():
    graph = Protocol(BASE)
    assert V not in graph.states[0].legal
    d = graph.take(0, DH, 0)
    assert all(a not in graph.states[d].legal for a in (DL, DH, V))
    a = graph.take(d, A, 1)
    v = graph.take(a, V, 0)
    assert graph.states[v].legal == (STOP0, STOP0+1)
    d = graph.take(0, DL, 0)
    a = graph.take(d, A, 1)
    v = graph.take(a, V, 0)
    assert B in graph.states[v].legal
    assert graph.states[graph.take(a, B, 0)].latest == 0
    with pytest.raises(ValueError):
        graph.take(a, A, 1)
    config = replace(BASE, compute=3, scheduling_compute=.1)
    planner = Planner(Protocol(config))
    assert planner.evaluate(planner.solve())["accuracy"] == pytest.approx(.75)


def test_main_reference_and_marginals():
    mass = prior_mass(BASE)
    y, z, xa, xb = STATES.T
    for typ in (0, 1):
        denominator = mass[z == typ].sum()
        assert mass[(z == typ) & (xa == y)].sum()/denominator == pytest.approx(.95 if typ == 0 else .55)
        assert mass[(z == typ) & (xb == y)].sum()/denominator == pytest.approx(.55 if typ == 0 else .95)
    config = replace(BASE, lambda_compute=0., lambda_comm=0.)
    planner = Planner(Protocol(config))
    result = planner.evaluate(planner.solve())
    assert (result["accuracy"], result["compute"], result["communication"]) == pytest.approx((.921, 3, 3))
    one = Planner(Protocol(replace(config, communication=1)))
    assert one.evaluate(one.solve())["accuracy"] == pytest.approx(.75)


def test_episode_replay_and_sampling():
    graph = Protocol(BASE)
    records = draw_tasks(BASE, 2000, "test")
    assert np.array_equal(records, draw_tasks(BASE, 2000, "test"))
    assert not np.array_equal(records, draw_tasks(BASE, 2000, "train"))
    bank = TaskBank(BASE, records)
    episode = Episode(graph, bank)
    policy = Planner(graph).solve()
    codes, correct = replay(graph, bank, policy)
    for i in range(50):
        s, done = episode.reset(i), False
        while not done:
            action = int(policy[s])
            s, _, reward, done = episode.step(action)
        assert codes[i] == 2*s+action-STOP0
        assert correct[i] == reward


def test_paired_sweep_matches_direct_arithmetic():
    uniform = np.array([.8, .1, .71, .95, .89, .03])
    network = np.array([1, 0, 0, 1, 1, 0], dtype=bool)
    penalty = np.array([.05, .07, .06, .09, .08, .04])
    pair = PairedLarge(uniform)
    for accuracy in (.75, .90, .98):
        actual = pair.summary(pair.moments(network, penalty), accuracy, .12)
        diff = network.astype(float) - (uniform < accuracy)
        u = diff-penalty+.12
        margin = 1.96*u.std(ddof=1)/len(u)**.5
        assert actual["accuracy_difference"] == pytest.approx(diff.mean())
        assert actual["utility_difference"] == pytest.approx(u.mean())
        assert actual["utility_ci"] == pytest.approx([u.mean()-margin, u.mean()+margin])


def test_q_repeats_and_selects_on_validation():
    graph = Protocol(BASE)
    validation = TaskBank(BASE, draw_tasks(BASE, 250, "validation"))
    result = train(graph, 1, validation, checkpoints=(300, 600))
    same = train(graph, 1, validation, checkpoints=(300, 600))
    policy, chosen, log, _, _, snapshots = result
    assert np.array_equal(policy, same[0])
    assert log == same[2]
    assert chosen == max(log, key=lambda item: item["utility"])["episodes"]
    assert np.array_equal(policy, snapshots[chosen//300-1])
    assert all(action in state.legal for action, state in zip(policy, graph.states))


def test_grid_counts_and_invalid_parameters():
    job_list = list(jobs(BASE))
    for label, expected in dict(E0=483, E1=252, E2=720, E3=198, E4=416, E5=11, mismatch=10, robust=6480).items():
        assert sum(len(labels(job, [label])) for job in job_list) == expected
    with pytest.raises(ValueError):
        replace(BASE, compute=-1)
    with pytest.raises(ValueError):
        replace(BASE, low_flip=1.05)
    with pytest.raises(ValueError):
        replace(BASE, scheduling_compute=.08)

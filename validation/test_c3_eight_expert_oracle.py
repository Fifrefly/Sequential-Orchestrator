import csv
import json

import pytest

from orchestrator.analysis import c3_eight_expert_oracle as pilot


@pytest.fixture(scope="module")
def certificate(tmp_path_factory):
    out = tmp_path_factory.mktemp("c3") / "eight-oracle"
    pilot.run(out)
    with (out / "exact.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    indexed = {
        (int(row["budget"]), row["profile"]): {
            k: v if k in ("profile", "best_fixed_subset", "called_experts") else int(v)
            for k, v in row.items()
        }
        for row in rows
    }
    assert len(indexed) == len(rows) == 12
    return indexed, json.loads((out / "config.json").read_text())


def test_frozen_expansion_and_original_joint_law(certificate):
    _, config = certificate
    costs = (1, 1, 1, 2, 3)
    accuracy = ((94, 55, 52, 85, 67), (54, 93, 56, 72, 84), (56, 53, 94, 64, 89))
    assert config["budgets"] == [3, 5, 8]
    assert config["call_cap"] == 4
    assert config["regime_weights"] == [4, 3, 3]
    source = pilot.full_worlds(pilot.MODELS["source"])
    assert len(source) == 192 and sum(w.mass for w in source) == 200000000000
    for name, expected in {
        "neutral": [(50, 50, 50)] * 3,
        "cyclic": [(86, 62, 62), (62, 86, 62), (62, 62, 86)],
        "mirrored": [(62, 62, 86), (62, 86, 62), (86, 62, 62)],
    }.items():
        model = pilot.MODELS[name]
        assert model.costs == (*costs, 2, 2, 2)
        assert model.accuracy == tuple(
            a + b for a, b in zip(accuracy, expected, strict=True)
        )
        worlds = pilot.full_worlds(model)
        assert (
            len(worlds)
            == len({(w.regime, w.truth, w.responses) for w in worlds})
            == 1536
        )
        assert min(w.mass for w in worlds) > 0
        assert sum(w.mass for w in worlds) == 200000000000000000
        pilot.check_source_marginal(worlds, source)


@pytest.mark.parametrize(
    "budget,source_wins,source_fixed,cyclic_wins,cyclic_fixed,states,histories",
    [
        (3, 157400000000, 157400000000, 157400000000, 157400000000, 85, 185),
        (5, 165839120000, 163715600000, 165839120000, 163715600000, 465, 3409),
        (8, 169159040000, 169159040000, 173572640000, 173572640000, 1633, 28273),
    ],
)
def test_exact_oracles_and_fixed_subsets(
    certificate,
    budget,
    source_wins,
    source_fixed,
    cyclic_wins,
    cyclic_fixed,
    states,
    histories,
):
    rows, _ = certificate
    for name, wins, fixed, scale in (
        ("source", source_wins, source_fixed, 1),
        ("neutral", source_wins, source_fixed, 10**6),
        ("cyclic", cyclic_wins, cyclic_fixed, 10**6),
        ("mirrored", cyclic_wins, cyclic_fixed, 10**6),
    ):
        row = rows[budget, name]
        assert row["oracle_num"] == row["wins"] == wins * scale
        assert row["fixed_num"] == fixed * scale
        assert row["embedded_source_num"] == source_wins * scale
        assert row["oracle_minus_source_num"] == (wins - source_wins) * scale
        assert row["oracle_minus_fixed_num"] == (wins - fixed) * scale
        assert row["terminal_mass"] == row["denominator"] == 200000000000 * scale
        assert row["peak_calls"] <= 4 and row["peak_bits"] <= budget
        assert row["calls_num"] <= 4 * row["denominator"]
        assert row["bits_num"] <= budget * row["denominator"]
        if name != "source":
            assert (
                row["evidence_states"] == states
                and row["ordered_histories"] == histories
            )
    if budget == 8:
        assert rows[budget, "cyclic"]["best_fixed_subset"] == "0 3 4 5"
        assert rows[budget, "mirrored"]["best_fixed_subset"] == "0 3 4 7"


@pytest.mark.parametrize(
    "budget,policy",
    [(8, lambda _: -1), (1, lambda _: 7), (8, lambda _: 0), (8, len)],
)
def test_replay_rejects_unknown_overbudget_repeat_and_overcap_calls(budget, policy):
    model = pilot.MODELS["cyclic"]
    with pytest.raises(ValueError, match="illegal replay action"):
        pilot.replay(model, budget, policy, pilot.full_worlds(model))


def test_zero_budget_and_incomplete_world_replay():
    model = pilot.MODELS["cyclic"]
    solution = pilot.exact(model, 0)
    worlds = pilot.full_worlds(model)
    assert solution.states == 1
    assert solution.policy(()) == model.stop[0]
    assert solution.wins * 2 == model.denominator
    with pytest.raises(ValueError, match="probability mass does not balance"):
        pilot.replay(model, 0, solution.policy, worlds[:-1])

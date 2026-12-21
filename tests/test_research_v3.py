import csv
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

from v3 import feedback, llm
from v3.certificate import m, solve, threshold_certificate
from v3.core import Bank, Budget, fit, frontier, replay, world
from v3.exact import formula
from v3.learning import WIDTH, State, evaluate, targets, train, weights
from v3.llm_formal import parse_reply, query
from v3.llm_policy import CAPS, Policy, execute
from v3.llm_policy import fit as fit_llm_policy
from v3.pilot_format import inspect_output

ROOT = Path(__file__).resolve().parents[1] / "results-v3"


@pytest.mark.parametrize(
    "p,q", [(0.5, 0.5), (0.5, 0.8), (0.8, 1.0), (0.65, 0.95), (0.93, 0.65), (0.7, 0.97)]
)
def test_optimal_envelope(p, q):
    for g in (0, 0.41, 1):
        bank = world(q, p, shared=g)
        b = Budget()
        trees = [fit(bank, b, k) for k in range(4)]
        vals = [t.stats[0] for t in trees]
        assert vals[2:] == pytest.approx(formula(p, q))
        assert min(np.diff(vals)) > -1e-10
        assert fit(bank, Budget(h=2)).stats[0] == pytest.approx(0.82)
        for tree in trees:
            assert bank.w @ replay(tree, bank, b)[:, :3] == pytest.approx(tree.stats)


def test_named_case():
    bank = world(0.95, 0.65)
    assert [fit(bank, Budget(), level).stats[0] for level in range(4)] == pytest.approx(
        [0.83, 0.83, 0.8635, 0.94]
    )
    assert formula(0.8, 1)[0] > 0.90
    assert formula(0.5, 0.8)[1] == pytest.approx(0.90)
    assert fit(world(0.95, 0.65, answers=True), Budget()).stats[0] < 0.90


def test_independent_rational_certificate():
    assert threshold_certificate() == (F(761181, 854630), F(29, 30))
    h = F(7, 40)
    assert solve(h, m * m - h * h, F(17, 20), tau=F(7, 10)) > F(9, 10)
    assert solve(h, m * m - h * h, F(17, 20)) < F(9, 10)


def test_budget_and_information():
    assert fit(world(), Budget(c=0)).stats == pytest.approx((0.5, 0, 0))
    s = State.initial([(5, 4), (5, 4)])
    msg = np.array([[1, 2, 0, 0], [1, 5, 1, 1]])
    s.step(np.array([0, 0]), msg)
    assert np.array_equal(*s.observe())
    assert not s.mask()[:, 0].any()
    with pytest.raises(ValueError):
        s.step(np.array([0, 0]), msg)
    with pytest.raises(ValueError):
        s.step(np.array([-1, 3]), msg)
    s.step(np.array([1, 1]), msg)
    assert s.mask()[:, 2:4].all()
    s.step(np.array([2, 3]), msg)
    assert not s.mask()[:, :4].any()


def test_stop_on_unseen_and_illegal():
    source = Bank.empirical([[0, 0], [0, 1]], [0, 1])
    b = Budget(costs=((1, 1), (1, 1)))
    t = fit(source, b)
    assert t.act == 1
    target = Bank.empirical([[0, 3]], [1])
    assert replay(t, target, b).tolist() == [[1, 1, 1, 1]]
    with pytest.raises(ValueError):
        replay(t, target, Budget(c=0, costs=b.costs))


def test_pareto():
    assert frontier(
        [(0.8, 2, 3), (0.8, 3, 2), (0.8, 3, 4), (0.7, 2, 3), (0.8, 2, 3)]
    ) == [0, 1, 4]
    assert frontier([]) == []
    with pytest.raises(ValueError):
        frontier([(float("nan"), 1, 2)])


def test_double_q_mask():
    w, t = [weights(np.random.default_rng(n)) for n in (1, 2)]
    w[-1][:] = [20, 9, 0, 0, 0, 0]
    t[-1][:] = [40, 3, 8, 6, 0, 0]
    mask = np.array([[False, True, True, True, True, True]] * 2)
    out = targets(
        w, t, np.zeros((2, WIDTH)), mask, np.array([-0.1, 1]), np.array([False, True])
    )
    assert out == pytest.approx([2.9, 1])


def test_learning_seed():
    pool = world().sample(40, np.random.default_rng(1))
    w1 = train(pool, pool, [(5, 4)], 2, 10)[0]
    w2 = train(pool, pool, [(5, 4)], 2, 10)[0]
    for a, b in zip(w1, w2, strict=True):
        np.testing.assert_equal(a, b)


def test_saved_models():
    with (ROOT / "learning.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2400 and min(float(r["loss"]) for r in rows) > -1e-9
    with np.load(ROOT / "learning.npz", allow_pickle=False) as data:
        for row in rows:
            if (
                row["seed"] != "0"
                or row["pool"] != "4000"
                or float(row["price_c"]) + float(row["price_m"])
            ):
                continue
            w = [data[f"{row['source']}_{i}"] for i in range(4)]
            bank = (
                world(0.95, 0.65)
                if row["domain"] == "iid"
                else world(0.65, 0.85, offset=0.03, shared=0.4)
            )
            stats = evaluate(w, bank, (int(row["C"]), int(row["M"])))
            assert stats == pytest.approx(
                [float(row[k]) for k in ("accuracy", "compute", "communication")]
            )


def test_split_and_paired_results():
    with (ROOT / "reviews/joint.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len({r["item"] for r in rows}) == len(rows)
    assert all((r["split"] == "ood") == (r["domain"] == "kitchen") for r in rows)
    with (ROOT / "reviews/paired.csv").open() as f:
        for row in csv.DictReader(f):
            assert float(row["delta"]) == pytest.approx(
                (int(row["wins"]) - int(row["losses"])) / int(row["n"])
            )
            if row["contrast"].endswith("L"):
                assert row["L_feasible"] == "True"


def test_llm_cache_integrity(tmp_path):
    item = {"uid": "id", "question": "Choose", "gold": "A", "labels": ["A", "B"]}
    llm.dump(tmp_path / "questions.jsonl", item)

    class Fake:
        n = 0

        def generate(self, prompt, limit):
            assert "gold" not in prompt
            self.n += 1
            return {
                "raw": json.dumps(
                    {
                        "reason": "explanation",
                        "answer": "A" if "Prior candidate" in prompt else "B",
                        "confidence": 0.9,
                    }
                ),
                "seconds": 0,
                "input_tokens": 4,
                "output_tokens": 2,
                "peak_bytes": 10,
            }

    engine = Fake()
    for _ in range(2):
        for role in "ABCL":
            llm.collect([item], engine, role, "r1", tmp_path / f"{role}.jsonl")
        llm.collect(
            [item],
            engine,
            "B",
            "r1",
            tmp_path / "handoff.jsonl",
            source=tmp_path / "A.jsonl",
        )
    assert engine.n == 7
    assert llm.score(tmp_path)["handoff_answer"]["corrected"] == 1
    (tmp_path / "L.jsonl").unlink()
    from v3.pilot_analysis import summarize

    small = summarize(tmp_path, include_baseline=False)
    assert small["n"] == 1
    assert small["B_handoff_vs_blind"]["answer"]["delta"] == 1
    assert set(small["generation"]) == {
        "A_blind",
        "B_blind",
        "C_blind",
        "handoff_answer",
        "handoff_structured",
        "handoff_text",
    }
    assert llm.parse("not json", [])["answer"] is None
    assert llm.normalize("1,000.0", []) == "1E+3"
    assert llm.normalize("1,0", []) is None


@pytest.mark.parametrize(
    "raw, expected",
    [
        ('{"answer":"B","reason":"why","confidence":1}', "B"),
        ('{"answer":"B. seawater","reason":"why","confidence":1}', "B"),
        ('{"answer":"B. rock","reason":"why","confidence":1}', None),
        ('```json\n{"answer":"seawater","reason":"why","confidence":1}\n```', "B"),
        ('{"answer":"seawater","option":"A","reason":"why","confidence":1}', None),
        ('{"answer":"B","reason":"why"}\n{"confidence":1}', None),
        ('{"answer":"B","reason":"why"}', None),
    ],
)
def test_pilot_format_replay(raw, expected):
    assert inspect_output(raw, {"A": "rock.", "B": "seawater."})[1] == expected


def test_formal_policy_round_trip_and_public_fetch():
    items = [
        {
            "uid": str(i),
            "stem": "word " * (1 + i % 2),
            "choices": {"A": "one", "B": "two"},
        }
        for i in range(16)
    ]
    gold = {item["uid"]: "A" if i % 4 < 2 else "B" for i, item in enumerate(items)}
    records = {role: {} for role in "ABC"}
    for i, item in enumerate(items):
        uid = item["uid"]
        for role, by_uid in records.items():
            by_uid[uid] = {
                "answer": gold[uid] if (i + "ABC".index(role)) % 3 else "A",
                "confidence": 0.5 if i % 2 else 0.9,
                "input_tokens": 4,
                "output_tokens": 2,
                "seconds": 0.1,
            }
    totals = []
    for level in range(4):
        policy = fit_llm_policy(items, records, gold, CAPS["main"], level, True, (0, 0))
        restored = Policy.from_dict(policy.as_dict())
        n = 0
        for item in items:
            visited = []

            def fetch(role, uid=item["uid"], visited=visited):
                visited.append(role)
                return records[role][uid]

            result = execute(restored, item, fetch)
            assert "".join(visited) == result["path"].replace("D", "")
            assert len(visited) == len(set(visited))
            assert result["compute"] <= CAPS["main"][0]
            assert result["wire_bytes"] <= CAPS["main"][1]
            n += result["answer"] == gold[item["uid"]]
        totals.append(n)
    assert totals == sorted(totals)
    raw = '```json\n{"confidence":0.8,"answer":"A. one","reason":"why"}\n```'
    assert parse_reply(raw, items[0]["choices"])["answer"] == "A"
    assert "exactly one of A, B" in query(items[0])
    assert "gold" not in query({**items[0], "gold": "hidden"})


def test_held_tree_distance():
    from v3.transfer import feasible

    base = set(feasible(Budget(4, 4)))
    assert base == set(feasible(Budget(4, 3)))
    assert base | {(0, 2, 3), (0, 3, 2)} == set(feasible(Budget(5, 3)))


def test_tables_and_path_pairs():
    from v3.tables import render

    assert render(ROOT) == (ROOT.parent / "research/tables.md").read_text()
    with (ROOT / "reviews/switches.csv").open() as f:
        switches = list(csv.DictReader(f))
    with (ROOT / "reviews/paired.csv").open() as f:
        for r in csv.DictReader(f):
            if (r["mode"], r["C"], r["M"], r["contrast"]) != (
                "structured",
                "5",
                "6",
                "S3-S2",
            ):
                continue
            rows = [s for s in switches if r["split"] == s["split"]]
            for col in ("count", "wins", "losses"):
                assert sum(int(s[col]) for s in rows) == int(
                    r["n" if col == "count" else col]
                )


def test_feedback_freeze_ignores_holdout_predictions_and_labels(tmp_path):
    source = ROOT / "reviews/joint.csv"
    with source.open() as f:
        rows = list(csv.DictReader(f))
    masked = tmp_path / "joint.csv"
    with masked.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            if row["split"] in {"test", "ood"}:
                row.update(dict.fromkeys(("y", "D", "A", "B", "C"), "hidden"))
            writer.writerow(row)
    assert feedback.prepare(masked) == feedback.prepare(source)

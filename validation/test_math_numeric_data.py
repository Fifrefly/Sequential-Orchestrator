import json
from fractions import Fraction

import pytest

from orchestrator.benchmarks import math_numeric_data as math


def test_literal_last_box_with_nested_and_escaped_braces():
    payload = r" \frac{3}{\{4\}} "
    solution = rf"\boxed{{1}} \\boxed{{9}} \boxedness{{7}} \boxed {{{payload}}}"
    assert math.boxed_substrings(solution) == ["1", payload]
    assert math.last_boxed(solution) == payload
    assert math.last_boxed(r"\boxed{(1, \boxed{2})}") == r"(1, \boxed{2})"
    assert math.last_boxed(r"\boxed{1} % \boxed{2}") == "1"
    assert math.last_boxed(r"\boxed{1} \boxed{\frac{2}{3}") is None
    assert math.last_boxed(r"\boxed{1} \boxed 2") is None


@pytest.mark.parametrize(
    ("literal", "value"),
    [
        ("007", Fraction(7)),
        (" -12 ", Fraction(-12)),
        ("+.5", Fraction(1, 2)),
        ("0.0100", Fraction(1, 100)),
        ("-6 / +4", Fraction(-3, 2)),
        (r"-\frac{6}{4}", Fraction(-3, 2)),
        (r"\dfrac{-2}{-4}", Fraction(1, 2)),
        (r"+\tfrac{0}{9}", Fraction(0)),
        ("9007199254740993", Fraction(9007199254740993)),
    ],
)
def test_numeric_parser_exact(literal, value):
    assert math.parse_numeric(literal) == value


@pytest.mark.parametrize(
    "literal",
    [
        "",
        "3.",
        "1,000",
        "1e3",
        "1+2",
        "4^2",
        "25%",
        "2 cm",
        "−5",
        "١",
        "1/0",
        r"\frac{2}{0}",
        r"\frac12",
        r"\frac{1.5}{3}",
        r"\sqrt{4}",
        r"\left(2,3\right)",
        r"2\pi",
        r"\text{two}",
        "1/2/3",
        "1\n2",
        "9" * 129,
        "__import__('os').system('false')",
    ],
)
def test_numeric_parser_rejects_unsupported_formats(literal):
    assert math.parse_numeric(literal) is None


@pytest.mark.parametrize(
    ("solution", "expected"),
    [
        ("the answer is 2", (None, "missing_box")),
        (r"\boxed{2} \boxed{3", (None, "malformed_box")),
        (r"\boxed{2} \boxed{3,4}", (None, "unsupported_box_value")),
        (r"\boxed{2} \boxed{3}", (None, "ambiguous_multiple_boxes")),
        (r"\boxed{\frac{1}{2}} \boxed{0.5}", ("1/2", "eligible")),
    ],
)
def test_gold_uses_last_box_and_rejects_ambiguity(solution, expected):
    assert math.numeric_gold(solution) == expected


def test_stem_dedup_and_prior_manifest(tmp_path):
    prior = tmp_path / "prior.json"
    prior.write_text(
        json.dumps({"dev": [{"question": " OLD Ｑ \nA. choice"}], "test": []})
    )
    records = [
        ({"group": math.group(stem), "status": "eligible"}, stem, gold)
        for stem, gold in [
            ("old q", "1"),
            ("X", "2"),
            ("  x", "2"),
            ("y", "4"),
            ("Y", "5"),
        ]
    ]
    eligible = math.disjoint_candidates(records, math.legacy_groups([prior]))
    assert [item[1] for item in eligible] == ["X"]
    assert [item["status"] for item, _, _ in records] == [
        "excluded_prior_stem",
        "eligible",
        "excluded_duplicate_stem",
        "excluded_conflicting_numeric_duplicate",
        "excluded_conflicting_numeric_duplicate",
    ]


def test_prepare_keeps_solutions_and_gold_out_of_prompts(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    shard = tmp_path / "math-algebra-test.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "problem": f"Problem {i}?",
                    "type": "Algebra",
                    "level": f"Level {i}",
                    "solution": rf"PRIVATE SOLUTION \boxed{{{i + 7}}}",
                }
                for i in (1, 2, 3)
            ]
        ),
        shard,
    )
    monkeypatch.setattr(math, "SHARDS", {"algebra": ("Algebra", 3, math.sha256(shard))})
    prior = tmp_path / "prior.jsonl"
    prior.write_text('{"stem": " problem 1? "}\n')
    out = tmp_path / "audit"
    audit = math.prepare(tmp_path, out, [prior])
    repeat = math.prepare(tmp_path, tmp_path / "repeat", [prior])
    assert audit == repeat
    assert audit["counts"] == {"eligible": 2, "excluded_prior_stem": 1}
    assert audit["dev_n"] == audit["unallocated_eligible_n"] == 1
    assert not audit["formal_eval_frozen"]
    prompt = json.loads((out / "manifest/dev.jsonl").read_text())
    label = json.loads((out / "labels/dev.jsonl").read_text())
    assert set(prompt) == {"uid", "group", "task", "category", "level", "stem"}
    assert prompt["uid"] == label["uid"] == audit["dev_uids"][0]
    assert label["gold"] in {"9", "10"}
    assert all("PRIVATE SOLUTION" not in p.read_text() for p in out.rglob("*.jsonl"))
    with pytest.raises(FileExistsError):
        math.prepare(tmp_path, out, [prior])

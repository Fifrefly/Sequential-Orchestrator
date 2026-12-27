from orchestrator.benchmarks.llm_feedback_judge import Item, Reply, Visible
from orchestrator.benchmarks.llm_feedback_screen import compare, select


def candidate(pair, n, coverage, s2, *, parsed=0.95):
    return {
        "pair": pair,
        "minimum_parsed_fraction": parsed,
        "raw_coverage": coverage,
        "s2_correct": s2,
        "raw_vs_anchor": {"net": n},
        "s2_vs_anchor": {"net": s2 - 10},
    }


def test_selection_preserves_guards_and_does_not_break_development_ties():
    anchor = candidate("BC", 0, 16, 10)
    assert select([anchor, candidate("BM", 1, 17, 14)]) == ("BC", [])
    assert select([anchor, candidate("BM", 4, 20, 9)]) == ("BC", [])
    assert select([anchor, candidate("BM", 4, 20, 11, parsed=0.94)]) == ("BC", [])
    assert select([anchor, candidate("BM", 2, 18, 11), candidate("CM", 3, 19, 10)]) == (
        "BM",
        ["BM"],
    )
    assert select([anchor, candidate("BM", 2, 18, 11), candidate("CM", 2, 18, 11)]) == (
        "BC",
        ["BM", "CM"],
    )


def test_compare_all_replacements_on_identical_questions():
    items = []
    for i in range(24):
        correct = Reply("X", 0.9, True)
        wrong = Reply("Y", 0.4, True)
        # The specialist brings six complementary wins; neither original arm can supply them.
        replies = {
            "A": correct if i % 4 else wrong,
            "B": correct if i % 4 in (1, 2) else wrong,
            "C": correct if i % 4 == 3 else wrong,
            "M": correct,
        }
        items.append(Item(str(i), str(i), Visible("subject", 3, replies), "X"))
    report = compare(items, "BCM")
    by_pair = {row["pair"]: row for row in report["cells"]}
    assert report["status"] == "screen_complete"
    assert by_pair.keys() == {"BC", "BM", "CM"}
    assert all(row["n"] == 24 for row in by_pair.values())
    assert by_pair["BC"]["raw_coverage"] == 18
    assert all(
        by_pair[pair]["raw_vs_anchor"]["corrected"] == 6 for pair in ("BM", "CM")
    )

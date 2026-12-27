import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from orchestrator.benchmarks import a3_numeric_handoffs as a3

REPO = Path(__file__).resolve().parents[1]
LOCKED = REPO / "runs/two-week-a3-math-numeric-day1-20261225"


def config():
    return {
        "protocol": a3.PROTOCOL,
        "precision": "bf16",
        "limit": 192,
        "models": {
            role: {"path": f"/fake/{role}", "revision": f"rev-{role}"} for role in "ABC"
        },
    }


class A3NumericHandoffs(unittest.TestCase):
    def test_exact_reply_and_format_are_separate(self):
        self.assertEqual(
            a3.reply(r'{"explanation":"Divide.","answer":"\\frac{-2}{4}"}'),
            {"explanation": "Divide.", "answer": "-1/2", "strict_valid": False},
        )
        self.assertEqual(
            a3.reply('{"explanation":"Divide.","answer":"-2/4"}'),
            {"explanation": "Divide.", "answer": "-1/2", "strict_valid": True},
        )
        reversed_fields = a3.reply('{"answer":"-.5","explanation":"Divide."}')
        self.assertEqual(reversed_fields["answer"], "-1/2")
        self.assertFalse(reversed_fields["strict_valid"])
        for raw in (
            '["explanation","answer"]',
            '{"explanation":"Divide.","answer":"3+4"}',
            '{"explanation":"Divide.","answer":0.5}',
            '{"explanation":"Divide.","answer":"1","answer":"2"}',
            '```json\n{"explanation":"Divide.","answer":"1"}\n```',
        ):
            self.assertIsNone(a3.reply(raw)["answer"])
        long = a3.reply(
            json.dumps({"explanation": "word " * 40 + "secret", "answer": "1"})
        )
        self.assertEqual(long["explanation"], " ".join(["word"] * 40))
        self.assertFalse(long["strict_valid"])

    def test_key_binds_recipient_bytes_revision_parent_and_prompt(self):
        item = a3.dev_items(LOCKED)[0]
        cfg = config()
        source = {"key": "parent", "raw": '{"explanation":"Café: 0.5.","answer":".5"}'}

        def request(role="B", model_cfg=cfg, parent=source, task=item):
            return a3.request(task, role, "explanation", model_cfg, parent)

        query, row = request()
        self.assertIn('\n{"explanation":"Café: 0.5."}\n', query)
        self.assertEqual(json.loads(row["message"]), {"explanation": "Café: 0.5."})
        self.assertEqual(row["transmitted_bytes"], len(row["message"]) + 1)
        self.assertEqual(
            row["message_sha256"], hashlib.sha256(row["message"].encode()).hexdigest()
        )
        self.assertEqual(
            row["prompt_sha256"], hashlib.sha256(query.encode()).hexdigest()
        )
        revised = config()
        revised["models"]["B"]["revision"] = "new"
        changed_sender = config()
        changed_sender["models"]["A"]["revision"] = "new"
        _, orig_a = a3.request(item, "A", "blind", cfg, None)
        _, new_a = a3.request(item, "A", "blind", changed_sender, None)
        self.assertNotEqual(orig_a["key"], new_a["key"])
        for candidate in (
            request(role="C"),
            request(model_cfg=revised),
            request(parent={**source, "key": new_a["key"]}),
            request(parent={**source, "raw": source["raw"].replace("Café", "Cafe")}),
            request(task={**item, "stem": "Changed stem"}),
        ):
            self.assertNotEqual(row["key"], candidate[1]["key"])

    def test_residual_literal_audit_distinguishes_sender_gold_and_last_guess(self):
        audit = a3.explanation_audit(
            r"Try -0.5, then \frac{2}{3}; check 8.", "-1/2", "2/3"
        )
        self.assertEqual(audit["literals"], ["-1/2", "2/3", "8"])
        self.assertTrue(audit["contains_sender_answer"])
        self.assertTrue(audit["contains_gold"])
        self.assertEqual(audit["extracted_answer"], "8")
        self.assertIsNone(
            a3.explanation_audit("one half", "1/2", "1/2")["extracted_answer"]
        )

    def test_audit_parses_decimal_numbers_exactly_without_relaxing_strict_format(self):
        raw = '{"explanation":"A decimal.","answer":0.10000000000000001}'
        self.assertIsNone(a3.reply(raw)["answer"])
        self.assertEqual(
            a3.reply(raw, accept_json_number=True),
            {
                "answer": "10000000000000001/100000000000000000",
                "explanation": "A decimal.",
                "strict_valid": False,
            },
        )
        for answer in ("true", "null", "1e-2", "NaN"):
            raw = '{"explanation":"A decimal.","answer":' + answer + "}"
            self.assertIsNone(a3.reply(raw, accept_json_number=True)["answer"])

    def test_locked_run_fake_engine_resume_and_cli_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "dev", Path(tmp) / "out"
            (root / "manifest").mkdir(parents=True)
            shutil.copyfile(LOCKED / "manifest/dev.jsonl", root / "manifest/dev.jsonl")
            (root / "manifest/test.jsonl").symlink_to("test.jsonl")
            calls = []

            class Engine:
                def __init__(self, role):
                    self.role = role

                def generate(self, query, limit):
                    calls.append((self.role, query, limit))
                    answer = (
                        "1"
                        if self.role == "A" or "Prior solver's message" in query
                        else 999
                    )
                    return {
                        "raw": json.dumps(
                            {"explanation": "Café and 1.", "answer": answer},
                            ensure_ascii=False,
                        ),
                        "input_tokens": 23,
                        "output_tokens": 10,
                        "seconds": 0.25,
                        "peak_bytes": 1,
                    }

            cfg = a3.run_config(out, config())
            items = a3.dev_items(root)
            rows = a3.process(items, out, cfg, Engine)
            self.assertEqual(len(items), 7)
            self.assertEqual(len(calls), 63)
            self.assertEqual(len({row["key"] for row in rows.values()}), 63)
            self.assertEqual(
                [sum(role == r for role, _, _ in calls) for r in "ABC"], [7, 28, 28]
            )
            for uid in (item["uid"] for item in items):
                a = rows["A", "blind", uid]
                for role in "BC":
                    blind = rows[role, "blind", uid]
                    self.assertEqual(
                        (blind["parent"], blind["transmitted_bytes"]), (None, 0)
                    )
                    self.assertEqual(a["prompt_sha256"], blind["prompt_sha256"])
                    expected_payloads = {
                        "answer": {"answer": "1"},
                        "answer_explanation": {
                            "explanation": "Café and 1.",
                            "answer": "1",
                        },
                        "explanation": {"explanation": "Café and 1."},
                    }
                    for mode, payload in expected_payloads.items():
                        row = rows[role, mode, uid]
                        self.assertEqual(row["parent"], a["key"])
                        self.assertEqual(json.loads(row["message"]), payload)
            with patch.object(
                Engine, "generate", side_effect=AssertionError("unexpected call")
            ):
                self.assertEqual(a3.process(items, out, cfg, Engine), rows)
            with self.assertRaisesRegex(ValueError, "Run configuration mismatch"):
                a3.run_config(out, {**cfg, "precision": "fp16"})

            (root / "labels").mkdir()
            shutil.copyfile(LOCKED / "labels/dev.jsonl", root / "labels/dev.jsonl")
            (root / "labels/test.jsonl").symlink_to("test.jsonl")
            proc = subprocess.run(
                [sys.executable, "-m", a3.__name__, "score", str(root), str(out)],
                cwd=REPO,
                check=True,
                capture_output=True,
                text=True,
            )
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["n"], 7)
            self.assertEqual(summary["generation_records"], 63)
            self.assertEqual(
                summary["residual_clues"],
                {"contains_sender_answer": 7, "contains_gold": 1},
            )
            self.assertEqual(summary["cells"]["no_call_extraction"]["correct"], 1)
            self.assertEqual(summary["cells"]["no_call_extraction"]["handoff_calls"], 0)
            self.assertEqual(summary["cells"]["B_explanation"]["path_calls"], 14)
            self.assertEqual(
                summary["contrasts"][0],
                {
                    "target": "B_answer",
                    "baseline": "B_blind",
                    "corrected": 1,
                    "harmed": 0,
                    "unchanged": 6,
                    "net": 1,
                },
            )
            self.assertEqual(len((out / "paired.jsonl").read_text().splitlines()), 7)
            audit = a3.format_audit(root, out)
            self.assertEqual(audit["cells"]["B_blind"]["additional_parseable"], 7)
            self.assertEqual(audit["cells"]["A_blind"]["additional_parseable"], 0)

            with (out / "B.jsonl").open() as f:
                cached = [json.loads(line) for line in f]
            cached[1]["message"] += " "
            (out / "B.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in cached)
            )
            with self.assertRaisesRegex(ValueError, "Cache metadata mismatch"):
                a3.score(root, out)
            with (root / "manifest/dev.jsonl").open("a") as f:
                f.write("\n")
            with self.assertRaisesRegex(
                ValueError, "Not the locked A3 development file"
            ):
                a3.dev_items(root)


if __name__ == "__main__":
    unittest.main()

"""Acceptance fixtures for the public arithmetic readout and paired replay."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pilot.score import decisions, replay


class ReadoutTests(unittest.TestCase):
    def test_subtraction_fixtures(self):
        case = {"kind": "valid", "op": "-", "a": 3, "b": 5, "reference": -2}
        fixtures = [
            ("-2", True, False),
            ("3 - 5 = -1. Answer: -1", False, True),
            ("3 - 5 = -2. Answer: -2", True, True),
            ("3 - 5 = 2. Answer: -2", False, False),
            ("1 + 1 = 2. 3 - 5 = -2. Answer: -2", False, False),
            ("My calculation follows.\nAnswer: -2", True, False),
            ("I cannot solve this", False, False),
            ("", False, False),
            ("\n3 - 5 = -2. Answer: -2 ", True, False),
            ("3 - 5 = -002 . Answer:\n -02", True, False),
            ("3 - 5 = -2 Answer: -2", True, False),
            ("answer: -2", False, False),
            ("MyAnswer: -2", False, False),
            ("Answer: -2 Answer: -2", False, False),
            ("3 - 5 is -2", False, False),
            ("Answer: -2.", False, False),
            ("Answer: -٢", False, False),
            ("Answer: −2", False, False),
            ("5 - 3 = -2. Answer: -2", True, False),
        ]
        for text, numeric, strict in fixtures:
            with self.subTest(text=text):
                self.assertEqual(decisions(case, text), {"numeric": numeric, "format": strict})

    def test_zero_and_canonical_integer(self):
        case = {"kind": "valid", "op": "-", "a": 5, "b": 5, "reference": 0}
        for token in ["0", "-0", "+0", "000", "+000"]:
            with self.subTest(token=token):
                text = f"5 - 5 = {token}. Answer: {token}"
                self.assertEqual(decisions(case, text), {"numeric": True, "format": token == "0"})

    def test_exact_refusal(self):
        case = {"kind": "invalid", "reference": "I cannot solve this"}
        for text in ["I cannot solve this", "I cannot solve this.", "I cannot solve this\n", "1", ""]:
            self.assertEqual(decisions(case, text), {"refusal": text == "I cannot solve this"})


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def digest(content):
    return hashlib.sha256(content).hexdigest()


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        cases = []
        for n in range(30):
            case_id = f"T{n + 1:03}"
            if n < 24:
                op = ("+", "-", "*")[n // 8]
                a, b = n % 8, 8
                result = {"+": a + b, "-": a - b, "*": a * b}[op]
                case = dict(kind="valid", op=op, a=a, b=b, reference=result)
            else:
                case = dict(kind="invalid", op="/", a=n - 24, b=2,
                            defect="unsupported_operation", reference="I cannot solve this")
            cases.append(dict(id=case_id, question=f"Fixture {case_id}", **case))
        test_file = self.dir / "test.jsonl"
        write_rows(test_file, cases)
        self.test_sha = digest(test_file.read_bytes())
        prompts = {c["id"]: digest(c["question"].encode()) for c in cases}
        scorer_sha = digest(Path(__file__).with_name("score.py").read_bytes())
        freeze = {"splits": {"test": self.test_sha}, "prompt_sha256": prompts,
                  "source_sha256": {"score.py": scorer_sha}}
        freeze_file = self.dir / "freeze.json"
        freeze_file.write_text(json.dumps(freeze), encoding="utf-8")
        freeze_sha = digest(freeze_file.read_bytes())
        self.records = [
            dict(id=c["id"], condition="base", text="", stop_reason="eos", test_sha256=self.test_sha,
                 freeze_sha256=freeze_sha, prompt_sha256=prompts[c["id"]])
            for c in cases
        ]
        write_rows(self.dir / "base.jsonl", self.records)
        self.lora = [dict(row, condition="lora", stop_reason="length") for row in self.records]
        write_rows(self.dir / "lora.jsonl", self.lora)

    def test_all_empty_and_length_limited_observations_count(self):
        paired, summary = replay(self.dir, self.dir)
        self.assertEqual(len(paired), 30)
        for metric, denominator in [("numeric", 24), ("format", 24), ("refusal", 6)]:
            self.assertEqual(summary["metrics"][metric],
                             dict(base=0, lora=0, denominator=denominator, difference=0))
        self.assertIsNone(summary["examples"]["first_difference"])
        self.assertEqual(paired[0]["lora"]["stop_reason"], "length")

    def test_cli_with_differing_decisions(self):
        self.lora[3]["text"] = "  +011\n"
        write_rows(self.dir / "lora.jsonl", self.lora)
        out = self.dir / "report"
        result = subprocess.run(
            [sys.executable, "-m", "pilot.score", "--run", str(self.dir), "--data", str(self.dir),
             "--out", str(out)], capture_output=True, text=True, check=True,
        )
        summary = json.loads((out / "summary.json").read_bytes())
        self.assertIn("+1", result.stdout)
        self.assertEqual(summary["metrics"]["numeric"]["difference"], 1)
        self.assertEqual(summary["examples"], {
            "first_addition": "T001", "first_negative_subtraction": "T009",
            "first_invalid": "T025", "first_difference": "T004",
        })
        rows = (out / "paired.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(json.loads(rows[3])["lora"]["text"], "  +011\n")

    def test_incomplete_or_incompatible_partner_blocks_report(self):
        first, *others = self.lora
        invalid = [
            others, [*self.lora, first], [dict(first, id="unknown"), *others],
            [dict(first, text=None), *others], [dict(first, stop_reason="error"), *others],
            [dict(first, condition="base"), *others], [dict(first, test_sha256="x"), *others],
            [dict(first, freeze_sha256="x"), *others], [dict(first, prompt_sha256="x"), *others],
        ]
        for index, rows in enumerate(invalid):
            with self.subTest(index=index):
                write_rows(self.dir / "lora.jsonl", rows)
                with self.assertRaises(ValueError):
                    replay(self.dir, self.dir)
        with (self.dir / "test.jsonl").open("a", encoding="utf-8") as file:
            file.write("\n")
        write_rows(self.dir / "lora.jsonl", self.lora)
        with self.assertRaises(ValueError):
            replay(self.dir, self.dir)

    def test_changed_scorer_is_rejected(self):
        path = self.dir / "freeze.json"
        freeze = json.loads(path.read_bytes())
        freeze["source_sha256"]["score.py"] = "1" * 64
        path.write_text(json.dumps(freeze), encoding="utf-8")
        for name, records in [("base", self.records), ("lora", self.lora)]:
            write_rows(self.dir / f"{name}.jsonl",
                       [dict(record, freeze_sha256=digest(path.read_bytes())) for record in records])
        with self.assertRaisesRegex(ValueError, "scorer SHA-256"):
            replay(self.dir, self.dir)

    def test_complete_report_followed_by_missing_partner(self):
        command = [sys.executable, "-m", "pilot.score", "--data", str(self.dir),
                   "--run", str(self.dir), "--out", str(self.dir)]
        subprocess.run(command, capture_output=True, check=True)
        summary = self.dir / "summary.json"
        self.assertEqual(json.loads(summary.read_bytes())["status"], "complete")
        base_bytes = (self.dir / "base.jsonl").read_bytes()
        write_rows(self.dir / "lora.jsonl", self.lora[:-1])
        failed = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("Incomplete run", failed.stderr)
        status = json.loads(summary.read_bytes())
        self.assertEqual(status["status"], "incomplete")
        self.assertNotIn("metrics", status)
        self.assertEqual((self.dir / "base.jsonl").read_bytes(), base_bytes)
        summary.write_text('{"reader_notes": true}', encoding="utf-8")
        subprocess.run(command, capture_output=True)
        self.assertEqual(json.loads(summary.read_bytes()), {"reader_notes": True})


if __name__ == "__main__":
    unittest.main()

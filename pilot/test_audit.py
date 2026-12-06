import json
import tempfile
import unittest
from pathlib import Path

from pilot.audit import audit
from pilot.data import generate


class SplitAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.data = Path(temporary.name)
        generate(self.data)

    def replace_first(self, split, source, **changes):
        path = self.data / (split + ".jsonl")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0] = {**source, **changes, "id": rows[0]["id"]}
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def test_rebuild_and_intersections(self):
        report = audit(self.data)
        generate(self.data)
        self.assertEqual(audit(self.data), report)
        self.assertEqual([report["splits"][key]["rows"] for key in ("train", "validation", "test")], [128, 24, 30])
        for values in report["test_overlaps"].values():
            self.assertEqual(set(values.values()), {0})

    def test_commutative_paraphrase(self):
        self.replace_first("train", dict(kind="valid", op="*", a=5, b=7,
                                        question="multiply five by seven", reference=35))
        with self.assertRaisesRegex(ValueError, "overlap"):
            audit(self.data)

    def test_invalid_paraphrase_and_casefold(self):
        source = dict(kind="invalid", op="+", a=None, b=11,
                      defect="missing_operand", reference="I cannot solve this")
        for question in ("WHAT is plus ELEVEN?!", "add and eleven"):
            with self.subTest(question=question):
                self.replace_first("validation", source, question=question)
                with self.assertRaisesRegex(ValueError, "overlap"):
                    audit(self.data)

    def test_wrong_subtraction_direction(self):
        self.replace_first("train", dict(kind="valid", op="-", a=12, b=7,
                                        question="subtract twelve from seven", reference=5))
        with self.assertRaisesRegex(ValueError, "wording"):
            audit(self.data)

    def test_wrong_reference(self):
        self.replace_first("train", dict(kind="valid", op="-", a=12, b=7,
                                        question="subtract seven from twelve", reference=19))
        with self.assertRaisesRegex(ValueError, "reference"):
            audit(self.data)


if __name__ == "__main__":
    unittest.main()

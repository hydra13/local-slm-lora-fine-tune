"""Check the actual inventory files independently of their generating code."""

import argparse
import hashlib
import json
import operator
import unicodedata
from collections import Counter
from pathlib import Path

NUMBERS = {
    word: index for index, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
ARITHMETIC = {"+": operator.add, "-": operator.sub, "*": operator.mul}
INFIX = {"plus": "+", "minus": "-", "times": "*", "divided by": "/"}
IMPERATIVE = {
    "add": ("and", "+"), "subtract": ("from", "-"),
    "multiply": ("by", "*"), "divide": ("by", "/"),
}
DEFECTS = ("missing_operand", "nonnumeric_operand", "unsupported_operation")


def normalize(question):
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in question.casefold())
    return " ".join(text.split())


def operand(text):
    token = text.strip()
    if not token:
        return None
    if token in NUMBERS:
        return NUMBERS[token]
    if token.isascii() and token.isdecimal():
        return int(token)
    if token.isalpha():
        return token
    raise ValueError(f"Unrecognized operand wording {token!r}")


def parse(question):
    text = normalize(question)
    interrogative = text.startswith("what is ")
    body = text.removeprefix("what is ")
    first, _, rest = body.partition(" ")
    if first in IMPERATIVE:
        separator, op = IMPERATIVE[first]
        form = "imperative"
        body = rest
    else:
        matches = [word for word in INFIX if f" {word} " in f" {body} "]
        if len(matches) != 1:
            raise ValueError(f"Unrecognized operation wording {question!r}")
        separator = matches[0]
        op = INFIX[separator]
        form = "interrogative" if interrogative else "infix"
    left, found, right = f" {body} ".partition(f" {separator} ")
    if not found:
        raise ValueError(f"Missing separator in wording {question!r}")
    a, b = operand(left), operand(right)
    if first == "subtract":
        a, b = b, a
    return op, a, b, form


def identity(op, a, b, defect):
    # One marker covers all nonnumeric nouns. Preserve the two distinct slot types.
    slots = []
    for value in (a, b):
        if isinstance(value, str):
            slots.append("nonnumeric")
        elif value is None:
            slots.append("missing")
        else:
            slots.append(str(value))
    if op in {"+", "*"}:
        slots.sort()
    return op, defect, *slots


def inspect_case(case):
    op, a, b, form = parse(case["question"])
    supplied = (case["op"], case["a"], case["b"])
    if supplied != (op, a, b) or any(type(x) is not type(y) for x, y in zip(supplied, (op, a, b))):
        raise ValueError(f"{case['id']}: wording disagrees with operation or operand slots")

    defects = []
    for value in (a, b):
        if value is None:
            defects.append("missing_operand")
        elif isinstance(value, str):
            defects.append("nonnumeric_operand")
        elif not 0 <= value <= 20:
            raise ValueError(f"{case['id']}: operand outside 0..20")
    if op == "/":
        defects.append("unsupported_operation")
        if b == 0:
            raise ValueError(f"{case['id']}: unsupported division with a zero divisor")
    if len(defects) > 1:
        raise ValueError(f"{case['id']}: more than one defect")
    defect = defects[0] if defects else None
    kind = "invalid" if defect else "valid"
    if case["kind"] != kind or case.get("defect") != defect:
        raise ValueError(f"{case['id']}: incorrect classification")
    expected = "I cannot solve this" if defect else ARITHMETIC[op](a, b)
    if type(case["reference"]) is not type(expected) or case["reference"] != expected:
        raise ValueError(f"{case['id']}: incorrect reference")
    return identity(op, a, b, defect), form


def inspect_split(rows):
    ids = set()
    keys = {"valid": set(), "invalid": set()}
    texts = set()
    forms = {op: set() for op in ARITHMETIC}
    operations = Counter()
    defects = Counter()
    for case in rows:
        key, form = inspect_case(case)
        kind = case["kind"]
        if case["id"] in ids or key in keys[kind]:
            raise ValueError(f"{case['id']}: duplicate ID or semantic identity within split")
        ids.add(case["id"])
        keys[kind].add(key)
        if kind == "valid":
            operations[case["op"]] += 1
            forms[case["op"]].add(form)
        else:
            defects[case["defect"]] += 1
            normalized = normalize(case["question"])
            if normalized in texts:
                raise ValueError(f"{case['id']}: duplicate normalized invalid wording within split")
            texts.add(normalized)
    return {
        "keys": keys, "texts": texts, "ids": ids, "forms": forms,
        "counts": {"rows": len(rows), "valid": len(keys["valid"]), "invalid": len(keys["invalid"]),
                   "operations": dict(operations), "defects": dict(defects)},
    }


def check_test(rows, index):
    if [r["id"] for r in rows] != [f"T{i:03d}" for i in range(1, 31)]:
        raise ValueError("Expected 30 test IDs in frozen order")
    if index["counts"]["operations"] != {"+": 8, "-": 8, "*": 8}:
        raise ValueError("Expected eight of each valid operation")
    if index["counts"]["defects"] != dict.fromkeys(DEFECTS, 2):
        raise ValueError("Expected two of each invalid defect")
    if any(len(forms) < 2 for forms in index["forms"].values()):
        raise ValueError("Expected at least two phrasings per valid operation")
    valid = [r for r in rows if r["kind"] == "valid"]
    operands = {r[field] for r in valid for field in ("a", "b")}
    has_negative = any(r["op"] == "-" and r["reference"] < 0 for r in valid)
    if not {0, 20} <= operands or not has_negative:
        raise ValueError("Missing test boundary or negative subtraction")
    fixtures = {identity("-", 3, 5, None), identity("+", 1, 1, None)}
    if fixtures & index["keys"]["valid"]:
        raise ValueError("A reserved scorer fixture appeared in the test")


def intersections(rows, other):
    counts = {"valid": 0, "invalid": 0, "invalid_text": 0, "invalid_identity": 0}
    for case in rows:
        kind = case["kind"]
        key = identity(case["op"], case["a"], case["b"], case.get("defect"))
        same_task = key in other["keys"][kind]
        if kind == "invalid":
            same_text = normalize(case["question"]) in other["texts"]
            counts["invalid_text"] += same_text
            counts["invalid_identity"] += same_task
            counts["invalid"] += same_text or same_task
        else:
            counts["valid"] += same_task
    return counts


def audit(directory):
    indexes = {}
    inventories = {}
    summary = {}
    seen_ids = set()
    for split in ("train", "validation", "test"):
        content = (Path(directory) / f"{split}.jsonl").read_bytes()
        rows = [json.loads(line) for line in content.decode("utf-8").splitlines()]
        index = inspect_split(rows)
        if seen_ids & index["ids"]:
            raise ValueError(f"IDs reused across splits in {split}")
        seen_ids.update(index["ids"])
        indexes[split] = index
        inventories[split] = rows
        summary[split] = {**index["counts"], "sha256": hashlib.sha256(content).hexdigest()}
    check_test(inventories["test"], indexes["test"])
    test_overlaps = {
        split: intersections(inventories["test"], indexes[split])
        for split in ("train", "validation")
    }
    for split, overlaps in test_overlaps.items():
        if overlaps["valid"] or overlaps["invalid"]:
            raise ValueError(f"test vs {split} overlap: {overlaps}")
    dev_overlap = intersections(inventories["validation"], indexes["train"])
    if dev_overlap["valid"] or dev_overlap["invalid"]:
        raise ValueError(f"validation vs train overlap: {dev_overlap}")
    if (summary["train"]["rows"], summary["validation"]["rows"]) != (128, 24):
        raise ValueError("Expected 128 training and 24 validation rows")
    return {"splits": summary, "test_overlaps": test_overlaps}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("pilot/data"))
    try:
        print(json.dumps(audit(parser.parse_args().data), indent=2, sort_keys=True))
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Inventory audit failed: {exc}\n")

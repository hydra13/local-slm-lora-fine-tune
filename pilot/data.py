"""Generate the three inventories from a fixed test design and a seeded development pool."""

import argparse
import json
import random
from pathlib import Path

from code_en.generate_dataset import NUMBER_WORDS, OPS

SEED = 20261206
PHRASES = {op["symbol"]: op["phrases"] for op in OPS.values()}
PHRASES["/"] = ["{a} divided by {b}", "what is {a} divided by {b}", "divide {a} by {b}"]
COMPUTE = {op["symbol"]: op["fn"] for op in OPS.values()}
TEST_VALID = {
    "+": [(8, 13), (0, 12), (2, 20), (17, 8), (14, 6), (9, 4), (16, 3), (11, 11)],
    "-": [(6, 14), (20, 8), (2, 15), (11, 11), (0, 9), (13, 4), (18, 17), (19, 20)],
    "*": [(7, 5), (0, 17), (20, 3), (14, 9), (6, 6), (8, 13), (1, 19), (12, 11)],
}
TEST_INVALID = [
    ("+", None, 11, 1), ("*", 8, None, 2),
    ("+", "cat", 12, 2), ("-", 14, "stone", 0),
    ("/", 15, 3, 1), ("/", 8, 2, 2),
]


def row(op, a, b, phrasing):
    def word(operand):
        if operand is None:
            return ""
        return NUMBER_WORDS.get(operand, operand)

    question = PHRASES[op][phrasing].format(a=word(a), b=word(b))
    case = {"question": " ".join(question.split()), "op": op, "a": a, "b": b}
    if op == "/":
        defect = "unsupported_operation"
    elif a is None or b is None:
        defect = "missing_operand"
    elif isinstance(a, str) or isinstance(b, str):
        defect = "nonnumeric_operand"
    else:
        return {**case, "kind": "valid", "reference": COMPUTE[op](a, b)}
    return {**case, "kind": "invalid", "defect": defect, "reference": "I cannot solve this"}


def reservation_key(op, a, b):
    # All bad nouns share one slot identity. Missing and nonnumeric slots differ.
    slots = [-1 if v is None else -2 if isinstance(v, str) else v for v in (a, b)]
    if op in {"+", "*"}:
        slots.sort()
    return op, *slots


def test_cases():
    cases = []
    for op, pairs in TEST_VALID.items():
        for index, (a, b) in enumerate(pairs):
            phrasing = (index + (2 if op == "-" else 0)) % 3
            cases.append(row(op, a, b, phrasing))
    cases.extend(row(*args) for args in TEST_INVALID)
    return cases


def development_cases(rng, reserved, per_op, invalid_counts):
    cases = []

    def draw(candidates, count):
        rng.shuffle(candidates)
        selected = 0
        for op, a, b in candidates:
            key = reservation_key(op, a, b)
            if key in reserved:
                continue
            reserved.add(key)
            cases.append(row(op, a, b, rng.randrange(3)))
            selected += 1
            if selected == count:
                return
        raise ValueError("Too few distinct candidate tasks")

    for op in COMPUTE:
        draw([(op, a, b) for a in range(21) for b in range(21)], per_op)

    for slot, count in zip((None, "stone"), invalid_counts[:2]):
        candidates = []
        for op in COMPUTE:
            for number in range(21):
                candidates.extend([(op, slot, number), (op, number, slot)])
        draw(candidates, count)
    draw([("/", a, b) for a in range(21) for b in range(1, 21)], invalid_counts[2])
    rng.shuffle(cases)
    return cases


def generate(directory):
    directory.mkdir(parents=True, exist_ok=True)
    test = test_cases()
    reserved = {reservation_key(c["op"], c["a"], c["b"]) for c in test}
    reserved.update({("-", 3, 5), ("+", 1, 1)})
    rng = random.Random(SEED)
    splits = [
        ("train", "D", development_cases(rng, reserved, 36, (7, 7, 6))),
        ("validation", "V", development_cases(rng, reserved, 6, (2, 2, 2))),
        ("test", "T", test),
    ]
    for split, prefix, cases in splits:
        with (directory / (split + ".jsonl")).open("w", encoding="utf-8", newline="\n") as output:
            for index, case in enumerate(cases, start=1):
                record = {"id": f"{prefix}{index:03d}", **case}
                output.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("pilot/data"))
    generate(parser.parse_args().out)

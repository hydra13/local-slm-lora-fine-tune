import argparse
import json
import random
from pathlib import Path


SYSTEM_PROMPT = (
    "You solve simple arithmetic tasks. "
    "Return exactly one line in this format: '<expression> = <result>. Answer: <result>'. "
    "If the task is invalid, return: 'I cannot solve this'."
)

NUMBER_WORDS = {
    0: "zero",
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
    11: "eleven",
    12: "twelve",
    13: "thirteen",
    14: "fourteen",
    15: "fifteen",
    16: "sixteen",
    17: "seventeen",
    18: "eighteen",
    19: "nineteen",
    20: "twenty",
}

OPS = {
    "plus": {
        "symbol": "+",
        "phrases": ["{a} plus {b}", "what is {a} plus {b}", "add {a} and {b}"],
        "fn": lambda a, b: a + b,
    },
    "minus": {
        "symbol": "-",
        "phrases": ["{a} minus {b}", "what is {a} minus {b}", "subtract {b} from {a}"],
        "fn": lambda a, b: a - b,
    },
    "mul": {
        "symbol": "*",
        "phrases": ["{a} times {b}", "what is {a} times {b}", "multiply {a} by {b}"],
        "fn": lambda a, b: a * b,
    },
}

INVALID_PROMPTS = [
    "ten minus",
    "add a cat and eight",
    "what is plus five",
    "twenty divided by yesterday",
    "multiply something",
]


def build_valid_example(rng: random.Random) -> dict:
    op = rng.choice(list(OPS.values()))
    a = rng.randint(0, 20)
    b = rng.randint(0, 20)
    question = rng.choice(op["phrases"]).format(a=NUMBER_WORDS[a], b=NUMBER_WORDS[b])
    result = op["fn"](a, b)
    answer = f"{a} {op['symbol']} {b} = {result}. Answer: {result}"
    return as_chat_example(question, answer)


def build_invalid_example(rng: random.Random) -> dict:
    return as_chat_example(rng.choice(INVALID_PROMPTS), "I cannot solve this")


def as_chat_example(question: str, answer: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data_en"))
    parser.add_argument("--train-size", type=int, default=1600)
    parser.add_argument("--valid-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    def build_rows(size: int) -> list[dict]:
        rows = []
        for _ in range(size):
            if rng.random() < 0.08:
                rows.append(build_invalid_example(rng))
            else:
                rows.append(build_valid_example(rng))
        rng.shuffle(rows)
        return rows

    write_jsonl(args.out / "train.jsonl", build_rows(args.train_size))
    write_jsonl(args.out / "valid.jsonl", build_rows(args.valid_size))

    print(f"Dataset written to {args.out.resolve()}")


if __name__ == "__main__":
    main()

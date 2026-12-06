"""Replay the frozen paired pilot from UTF-8 JSON evidence, without a model."""

import argparse
import hashlib
import json
import operator
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile


OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul}
REFUSAL = "I cannot solve this"
INTEGER = r"[+-]?[0-9]+"


def has_value(token, reference):
    """Compare an already parsed decimal token, accepting signs and leading zeros."""
    digits = token.lstrip("+-").lstrip("0") or "0"
    canonical = "-" + digits if token.startswith("-") and digits != "0" else digits
    return canonical == str(reference)


def numeric_passes(text, reference):
    trimmed = text.strip()
    if re.fullmatch(INTEGER, trimmed):
        return has_value(trimmed, reference)
    fields = re.split(r"\bAnswer:", trimmed)
    if len(fields) != 2:
        return False
    prefix, declared = fields
    token = declared.lstrip()
    if not re.fullmatch(INTEGER, token) or not has_value(token, reference):
        return False
    if "=" not in prefix:
        return True
    equation_result = prefix.split("=", 1)[1]
    match = re.fullmatch(rf"\s*({INTEGER})\s*\.?\s*", equation_result)
    return match is not None and has_value(match[1], reference)


def decisions(case, text):
    if case["kind"] == "invalid":
        return {"refusal": text == REFUSAL}
    a, op, b = case["a"], case["op"], case["b"]
    expression = re.escape(f"{a} {op} {b} = ")
    strict = re.fullmatch(expression + r"(0|-?[1-9][0-9]*)\. Answer: \1", text)
    return {"numeric": numeric_passes(text, OPS[op](a, b)), "format": strict is not None}


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def indexed_rows(content, label):
    records = {}
    for line in content.splitlines():
        row = json.loads(line)
        case_id = row["id"]
        if not isinstance(case_id, str) or case_id in records:
            raise ValueError(f"{label}: invalid or duplicate ID {case_id!r}")
        records[case_id] = row
    return records


def check_cases(cases):
    if list(cases) != [f"T{n:03}" for n in range(1, 31)]:
        raise ValueError("expected the 30 frozen test IDs in order")
    valid = [row for row in cases.values() if row["kind"] == "valid"]
    if len(valid) != 24:
        raise ValueError("expected 24 valid cases")
    for row in cases.values():
        if row["kind"] == "valid" and row["op"] in OPS:
            if any(type(row[k]) is not int or not 0 <= row[k] <= 20 for k in ("a", "b")):
                raise ValueError(f"{row['id']}: invalid arithmetic operands")
            expected = OPS[row["op"]](row["a"], row["b"])
        elif row["kind"] == "invalid":
            expected = REFUSAL
        else:
            raise ValueError(f"{row['id']}: unknown class or operator")
        if type(row["reference"]) is not type(expected) or row["reference"] != expected:
            raise ValueError(f"{row['id']}: reference disagrees with recorded task")


def load_observations(run, condition, prompts, test_sha, freeze_sha):
    records = indexed_rows((run / f"{condition}.jsonl").read_bytes(), condition)
    if records.keys() != prompts.keys():
        difference = sorted(records.keys() ^ prompts.keys())
        raise ValueError(f"{condition}: mismatched test IDs {difference}")
    for case_id, record in records.items():
        required = {"condition": condition, "test_sha256": test_sha,
                    "freeze_sha256": freeze_sha, "prompt_sha256": prompts[case_id]}
        for key, expected in required.items():
            if record.get(key) != expected:
                raise ValueError(f"{condition} {case_id}: mismatched {key}")
        if record.get("stop_reason") not in ("eos", "length") or not isinstance(record.get("text"), str):
            raise ValueError(f"{condition} {case_id}: missing completed continuation")
    return records


def replay(data, run):
    test_bytes = (data / "test.jsonl").read_bytes()
    freeze_bytes = (run / "freeze.json").read_bytes()
    test_sha, freeze_sha = sha256(test_bytes), sha256(freeze_bytes)
    freeze = json.loads(freeze_bytes)
    if freeze["source_sha256"]["score.py"] != sha256(Path(__file__).read_bytes()):
        raise ValueError("scorer SHA-256 differs from the freeze")
    if freeze["splits"]["test"] != test_sha:
        raise ValueError("test inventory SHA-256 differs from the freeze")
    cases = indexed_rows(test_bytes, "test")
    check_cases(cases)
    prompts = freeze["prompt_sha256"]
    if prompts.keys() != cases.keys() or any(
        not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)
        for value in prompts.values()
    ):
        raise ValueError("frozen prompt SHA-256 values do not cover the test")
    observations = {
        name: load_observations(run, name, prompts, test_sha, freeze_sha) for name in ("base", "lora")
    }
    metrics = {name: dict(base=0, lora=0, denominator=0) for name in ("numeric", "format", "refusal")}
    examples = dict(first_addition=None, first_negative_subtraction=None, first_invalid=None,
                    first_difference=None)
    paired = []
    for case_id, case in cases.items():
        pair = dict(case)
        for condition, records in observations.items():
            raw = records[case_id]
            passes = decisions(case, raw["text"])
            pair[condition] = dict(text=raw["text"], stop_reason=raw["stop_reason"], passes=passes)
            for metric, passed in passes.items():
                metrics[metric][condition] += int(passed)
        for metric in pair["base"]["passes"]:
            metrics[metric]["denominator"] += 1
        selections = {
            "first_addition": case["kind"] == "valid" and case["op"] == "+",
            "first_negative_subtraction": (case["kind"] == "valid" and case["op"] == "-"
                                           and case["reference"] < 0),
            "first_invalid": case["kind"] == "invalid",
            "first_difference": pair["base"]["passes"] != pair["lora"]["passes"],
        }
        for name, selected in selections.items():
            if selected and examples[name] is None:
                examples[name] = case_id
        paired.append(pair)
    for result in metrics.values():
        result["difference"] = result["lora"] - result["base"]
    return paired, {"producer": "pilot.score", "status": "complete",
                    "freeze_sha256": freeze_sha, "test_sha256": test_sha,
                    "metrics": metrics, "examples": examples}


def write_output(path, content):
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            file.write(content.encode("utf-8"))
            file.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def invalidate_previous_summary(path):
    """Mark only this tool's own prior report at the requested destination."""
    try:
        previous = json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError):
        return
    if isinstance(previous, dict) and previous.get("producer") == "pilot.score":
        status = {"producer": "pilot.score", "status": "incomplete"}
        write_output(path, json.dumps(status, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "run", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    try:
        paired, summary = replay(args.data, args.run)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        invalidate_previous_summary(args.out / "summary.json")
        parser.exit(1, f"Incomplete run: {exc}. No scores generated.\n")
    args.out.mkdir(parents=True, exist_ok=True)
    write_output(args.out / "paired.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in paired))
    write_output(args.out / "summary.json", json.dumps(summary, indent=2) + "\n")
    print("| Measure | Base | LoRA | Difference in passes |")
    print("| --- | ---: | ---: | ---: |")
    names = {"numeric": "Numeric accuracy", "format": "Strict one-line format", "refusal": "Exact refusal"}
    for metric, r in summary["metrics"].items():
        den = r["denominator"]
        print(f"| {names[metric]} | {r['base']}/{den} | {r['lora']}/{den} | {r['difference']:+d} |")


if __name__ == "__main__":
    sys.exit(main())

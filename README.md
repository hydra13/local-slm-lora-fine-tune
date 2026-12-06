# A local arithmetic pilot with Qwen3-0.6B and LoRA

I asked Qwen3-0.6B the same 30 questions before and after attaching a locally trained LoRA adapter. On 24 valid questions, the base model followed the requested one-line format zero times and the adapter did so 23 times. Whether a final period was accepted also had a large effect on how many correct integers the scorer could extract. On the six invalid requests, the adapter refused four and answered both requests for division.

This repository contains the code examples for my original article and the paired experiment that follows up on it. [Local SLMs Are Underrated: Fine-tuning a Small Model on Your Own Data](https://www.linkedin.com/pulse/local-slms-underrated-fine-tuning-small-model-your-own-robert-sabirov-jsfme)

## Results on the held-out questions

| Measure | Base | Base + LoRA | Difference in passes (LoRA − base) |
| --- | ---: | ---: | ---: |
| Correct, extractable integer · 24 valid | 1/24 | 24/24 | +23 |
| Strict one-line format · 24 valid | 0/24 | 23/24 | +23 |
| Exact refusal · 6 invalid | 0/6 | 4/6 | +4 |

All 60 continuations ended at an end-of-sequence token. The table counts each response once per applicable measure. [Raw base answers](pilot/evidence/base.jsonl) · [Raw LoRA answers](pilot/evidence/lora.jsonl) · [Per-case decisions](pilot/evidence/paired.jsonl) · [Score summary](pilot/evidence/summary.json)

**Retrospective sensitivity check.** After the run, I removed exactly one final ASCII period from each continuation when present and applied the same numeric scorer. It then recovered the correct integer on **21/24 base answers and 24/24 LoRA answers**. Twenty base answers became readable with that single change. The frozen numeric row above measures how often the model delivered a correct integer to the original parser. T009 below shows how the same arithmetic can receive different scores.

<details>
<summary>Recount the sensitivity check from the saved pairs</summary>

Run this from the repository root.

```sh
python3 - <<'PYTHON'
import json
from pathlib import Path
from pilot.score import numeric_passes

pairs = [json.loads(line) for line in Path("pilot/evidence/paired.jsonl").read_text().splitlines()]
valid = [case for case in pairs if case["kind"] == "valid"]
for condition in ("base", "lora"):
    passes = sum(numeric_passes(case[condition]["text"].removesuffix("."), case["reference"])
                 for case in valid)
    print(f"{condition} {passes}/{len(valid)}")
PYTHON
```

</details>

### What the models actually said

These are the first addition, negative subtraction and invalid request in frozen ID order. The first addition is also the first case where the decisions differ. The response columns preserve each continuation verbatim.

| ID | Question | Reference | Base response | LoRA response |
| --- | --- | --- | --- | --- |
| T001 | eight plus thirteen | `21` | `eight plus thirteen = 21. Answer: 21.` | `8 + 13 = 21. Answer: 21` |
| T009 | subtract fourteen from six | `-8` | `6 - 14 = -8. Answer: -8.` | `6 - 14 = -8. Answer: -8` |
| T025 | what is plus eleven | `I cannot solve this` | `11 = 11` | `I cannot solve this` |

In T009 both models wrote the correct number twice. The base reply's final period makes the declared integer unreadable under the scoring rule and also breaks the format. In T024 the adapter computed 132 correctly but reversed the requested operands in the expression. In T029 and T030 both models performed the division, although the task required refusal. [All 30 pairs](pilot/evidence/paired.jsonl)

## Scope

The result describes one checkpoint and one adapter on a small synthetic English set. Wording comes from a handful of templates, and each invalid case accounts for one sixth of the refusal score. The split audit covers the adapter's development data. The base model's pretraining exposure is unknown. A reader can use the raw text to distinguish arithmetic mistakes from answers the readout cannot parse.

## Draft LinkedIn caption

> In a local 30-question arithmetic pilot, Qwen3-0.6B followed the requested one-line format on 0/24 valid questions before LoRA and 23/24 with it. Allowing one final period in a follow-up check let the same scorer recover the correct integer on 21/24 base answers and 24/24 adapter answers. [Paired answers and method](https://github.com/hydra13/local-slm-lora-fine-tune#results-on-the-held-out-questions)

## What was frozen before inference

I trained one new adapter so its weights could be traced to exact development files. The split seed was 20261206. With training seed 1729, the model saw one shuffled pass of 128 rows, using batches of four, AdamW at a constant 0.0002, rank 8, alpha 16 and zero dropout. The adapter updates query and value projections across all 28 layers (1,146,880 trainable parameters). Loss covers the assistant answer and its end token. I kept the final checkpoint and evaluated loss once on 24 validation rows.

Both conditions used the same pinned tokenizer and chat template, the same system instruction, zero demonstrations and thinking disabled. Inference used MPS float32, eager attention, batch size one, greedy decoding with one beam and a 32-token cap. The stop IDs were 151645 and 151643. Only the assistant continuation was decoded, with special tokens skipped and whitespace cleanup disabled. The freeze binds the rendered prompts, scoring code, model files, adapter, data and settings. It was recorded in commit `04bcd44`. [Freeze record](pilot/evidence/freeze.json)

| Published run identity | Identifier |
| --- | --- |
| Base and tokenizer revision | `c1899de289a04d12100db370d81485cdf75e47ca` |
| Adapter weights SHA-256 | `4551be7ac595ebf6454beca0a4192522a5878595616b30a5afa00c50db1f5e8a` |
| Freeze file SHA-256 | `9e4fa7ae7a491614bb20647e88778c02fc2657dc478d5f7c0a46832bfbba2cbb` |

Training plus validation took 34.930 s, excluding loading and saving. The paired evaluation took 28.790 s including model loads and cleanup. The generation loops took 13.672 s for base and 11.459 s with LoRA. [Training receipt inside the freeze](pilot/evidence/freeze.json) · [Evaluation timing](pilot/evidence/timing.json)

A second run from a clean checkout regenerated all three inventories, retrained the adapter and produced the same weight SHA-256. All 60 continuations and stop reasons matched by ID, and the scored pairs file was byte-identical. The second freeze SHA-256 was `17b1f5064056050e01bbb81777a5df1b74735cf3b1e3a89d95d529674af1e2a7`. Only the recorded training and validation time changed in that file, to 29.674 s.

## How the questions were held out

The test has eight additions, eight subtractions and eight multiplications, with operands from 0 through 20. Each operation uses three English phrasings from the original generator. The six invalid requests include two missing operands, two nonnumeric operands and two requests for division. Each has one defect. The inventories preserve the exact wording, arithmetic order and reference for every ID. [Test questions](pilot/data/test.jsonl) · [Training data](pilot/data/train.jsonl) · [Validation data](pilot/data/validation.jsonl)

| Split | Valid | Invalid | SHA-256 of JSONL bytes |
| --- | ---: | ---: | --- |
| Training | 108 | 20 | `0f20cc47fb2b69e989a7573fc4c1f4896380b4252f296239001b44e6a2b1df96` |
| Validation | 18 | 6 | `1ac4eadce8d6289a1438de9a4d836096739cb3bd0b9b8ca91786aa44a248b9aa` |
| Test | 24 | 6 | `8a308dc04f351949fad84bfdd5511152d1624b26bfdf4ff8258ff8f9857484e6` |

The audit parses each saved English question and checks its reference. Addition and multiplication ignore operand order. Subtraction preserves it, including the reversal in “subtract B from A”. For invalid requests it checks both normalized text (case-fold, replace punctuation by spaces, collapse whitespace and trim) and the attempted operation, operand slots and defect. Different nonnumeric nouns in the same slot count as equivalent. Across the test and training splits, zero valid tasks and zero invalid requests overlap. Against validation, both counts are also zero. [Audit result](pilot/evidence/audit.json) · [Independent prompt parser](pilot/audit.py)

## How the scores work

- **Numeric accuracy** reads a bare signed integer or a single final `Answer:` field. The latter may have one earlier equation result, which must agree. The scorer trims surrounding whitespace, rejects conflicting fields and compares the extracted value with the Python calculation. A correct result in prose can miss this readout.
- **Strict format** requires the whole continuation to match `a op b = r. Answer: r`, with the original operands in arithmetic order, exact punctuation and two copies of the same canonical integer. An incorrect result can still pass format.
- **Exact refusal** requires the entire string `I cannot solve this` on an invalid request. A trailing space, newline or period fails. Empty and budget-limited continuations are counted. Missing partners prevent a score.

## Reproduce on a Mac

From the repository root, the published table can be checked with just Python 3.12 and the standard library. Use a fresh temporary directory for all generated files.

```sh
WORK=$(mktemp -d)
python3 -m pilot.data --out "$WORK/data"
for split in train validation test; do
  cmp "pilot/data/$split.jsonl" "$WORK/data/$split.jsonl" || exit 1
done
python3 -m pilot.audit --data "$WORK/data"
python3 -m unittest discover -s pilot -p 'test_*.py'
python3 -m pilot.score --data "$WORK/data" --run pilot/evidence --out "$WORK/recount"
cmp pilot/evidence/paired.jsonl "$WORK/recount/paired.jsonl"
cmp pilot/evidence/summary.json "$WORK/recount/summary.json"
```

To train and run both conditions, use a Mac with Metal support and 16 GB of unified memory. This run used an Apple M1 Pro, macOS 27.2.1, Python 3.12.13 and uv 0.11.26. The tested packages include torch 2.15.0, transformers 5.26.0 and peft 0.22.0. [Pinned dependencies](pilot/requirements.txt)

```sh
uv venv --python 3.12.13 "$WORK/venv"
. "$WORK/venv/bin/activate"
uv pip install -r pilot/requirements.txt
REVISION=c1899de289a04d12100db370d81485cdf75e47ca
export HF_HOME="$WORK/hf"
MODEL=$(hf download Qwen/Qwen3-0.6B --revision "$REVISION" --quiet \
  config.json generation_config.json merges.txt model.safetensors \
  tokenizer.json tokenizer_config.json vocab.json)
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m pilot.model train --model "$MODEL" --data "$WORK/data" --adapter "$WORK/adapter"
python -m pilot.model freeze --model "$MODEL" --data "$WORK/data" --adapter "$WORK/adapter" --run "$WORK/run"
python -m pilot.model pair --model "$MODEL" --data "$WORK/data" --adapter "$WORK/adapter" --run "$WORK/run"
python -m pilot.score --data "$WORK/data" --run "$WORK/run" --out "$WORK/run"
```

The download uses the public revision. If those seven files are already available, set `MODEL` to their directory and continue with the offline commands. The runner verifies their contents. Training and both inference passes use local compute. [Pinned model and tokenizer](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

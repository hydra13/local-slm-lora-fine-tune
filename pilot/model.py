"""Train one local adapter, freeze the experiment, and collect paired continuations."""
import argparse
import fcntl
import gc
import hashlib
import json
import os
import platform
import random
import subprocess
import tempfile
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from code_en.generate_dataset import SYSTEM_PROMPT

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
# SHA-256 of each exact public input. Only these files enter the loader's directory.
MODEL_FILES = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
SEED = 1729
BATCH = 4
TRAINING = {
    "seed": SEED, "order": "Python Random(seed).shuffle once in file order",
    "epochs": 1, "batch_size": BATCH, "gradient_accumulation": 1,
    "rank": 8, "alpha": 16, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"],
    "optimizer": "AdamW", "learning_rate": 0.0002, "betas": [0.9, 0.999],
    "eps": 1e-8, "weight_decay": 0, "schedule": "constant", "gradient_clipping": False,
    "loss": "assistant token cross entropy including im_end, prompt and padding masked",
    "selection": "final epoch; validation loss recorded once after training",
}
GENERATION = {
    "do_sample": False, "num_beams": 1, "max_new_tokens": 32,
    "eos_token_id": [151645, 151643], "pad_token_id": 151643, "bos_token_id": 151643,
    "use_cache": True, "repetition_penalty": 1.0,
    "temperature": 1.0, "top_k": 50, "top_p": 1.0,
}
RUNTIME = {"device": "mps", "dtype": "float32", "attention": "eager"}
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def json_bytes(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def read_rows(directory, split):
    data = (directory / f"{split}.jsonl").read_bytes()
    return [json.loads(line) for line in data.splitlines()], hashlib.sha256(data).hexdigest()


@contextmanager
def snapshot(model_dir):
    """Exclude extra config, adapter files and alternative weights in a local download."""
    with tempfile.TemporaryDirectory(prefix="qwen-pinned-") as tmp:
        source = Path(tmp)
        for name, digest in MODEL_FILES.items():
            original = model_dir / name
            if file_hash(original) != digest:
                raise ValueError(f"wrong content for pinned {name}")
            (source / name).symlink_to(original.resolve())
        yield source


def environment():
    def sysctl(key):
        return subprocess.check_output(["sysctl", "-n", key], text=True).strip()

    names = ["torch", "transformers", "peft", "accelerate", "huggingface-hub", "tokenizers", "safetensors"]
    return {
        "chip": sysctl("machdep.cpu.brand_string"), "memory_bytes": int(sysctl("hw.memsize")),
        "macos": platform.mac_ver()[0], "architecture": platform.machine(),
        "python": platform.python_version(), "packages": {name: version(name) for name in names},
    }


def load_base(source):
    return AutoModelForCausalLM.from_pretrained(
        source, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    )


def render(tokenizer, question):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def training_example(tokenizer, row):
    prompt_ids = tokenizer.encode(render(tokenizer, row["question"]), add_special_tokens=False)
    answer = row["reference"]
    if row["kind"] == "valid":
        answer = f"{row['a']} {row['op']} {row['b']} = {answer}. Answer: {answer}"
    target = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    return prompt_ids + target, [-100] * len(prompt_ids) + target


def batch_loss(model, batch, pad_id):
    width = max(len(ids) for ids, _ in batch)
    ids, labels, attention = [], [], []
    tokens = 0
    for inp, target in batch:
        pad = width - len(inp)
        ids.append(inp + [pad_id] * pad)
        labels.append(target + [-100] * pad)
        attention.append([1] * len(inp) + [0] * pad)
        tokens += sum(x != -100 for x in target)

    def tensor(rows):
        return torch.tensor(rows, dtype=torch.long, device="mps")

    loss = model(input_ids=tensor(ids), attention_mask=tensor(attention),
                 labels=tensor(labels), use_cache=False).loss
    if not torch.isfinite(loss).item():
        raise ValueError("non-finite development loss")
    return loss, tokens


def train(args, source, tokenizer):
    if args.adapter.exists():
        raise ValueError("choose a new adapter directory")
    train_rows, train_hash = read_rows(args.data, "train")
    val_rows, val_hash = read_rows(args.data, "validation")
    if (len(train_rows), len(val_rows)) != (128, 24):
        raise ValueError("expected the configured development budget of 128/24 rows")
    random.Random(SEED).shuffle(train_rows)
    examples = [training_example(tokenizer, row) for row in train_rows]
    validation = [training_example(tokenizer, row) for row in val_rows]
    model = get_peft_model(load_base(source), LoraConfig(
        r=TRAINING["rank"], lora_alpha=TRAINING["alpha"], lora_dropout=TRAINING["dropout"],
        target_modules=TRAINING["target_modules"], bias="none", task_type="CAUSAL_LM",
    ))
    model.peft_config["default"].base_model_name_or_path = MODEL
    model.peft_config["default"].revision = REVISION
    model.to("mps").train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=TRAINING["learning_rate"], betas=TRAINING["betas"],
                                  eps=TRAINING["eps"], weight_decay=TRAINING["weight_decay"], foreach=False)
    torch.mps.synchronize()
    start = time.perf_counter()
    for offset in range(0, len(examples), BATCH):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = batch_loss(model, examples[offset:offset + BATCH], tokenizer.pad_token_id)
        loss.backward()
        optimizer.step()
        if (offset + BATCH) % 16 == 0:
            print(f"Trained {offset + BATCH}/{len(examples)} rows", flush=True)
    model.eval()
    val_loss_sum, val_tokens = 0.0, 0
    with torch.inference_mode():
        for offset in range(0, len(validation), BATCH):
            loss, n = batch_loss(model, validation[offset:offset + BATCH], tokenizer.pad_token_id)
            val_loss_sum += loss.item() * n
            val_tokens += n
    torch.mps.synchronize()
    elapsed = time.perf_counter() - start

    args.adapter.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.adapter.parent) as tmp:
        staged = Path(tmp) / "adapter"
        model.save_pretrained(staged, save_embedding_layers=False)
        receipt = {
            "model": MODEL, "revision": REVISION, "runtime": RUNTIME, "recipe": TRAINING,
            "environment": environment(), "model_files_sha256": MODEL_FILES, "system_prompt": SYSTEM_PROMPT,
            "runner_sha256": file_hash(Path(__file__)),
            "train_sha256": train_hash, "validation_sha256": val_hash,
            "train_count": len(train_rows), "validation_count": len(val_rows),
            "trainable_parameters": sum(p.numel() for p in params),
            "validation_token_mean_loss": val_loss_sum / val_tokens,
            "seconds_training_and_validation": round(elapsed, 3),
            "adapter_sha256": {name: file_hash(staged / name) for name in ADAPTER_FILES},
        }
        (staged / "training.json").write_bytes(json_bytes(receipt))
        staged.rename(args.adapter)
    print(json.dumps(receipt["adapter_sha256"]), flush=True)


def build_freeze(args, tokenizer):
    from pilot.audit import audit

    audit_report = audit(args.data)
    splits = {k: v["sha256"] for k, v in audit_report["splits"].items()}
    rows, test_hash = read_rows(args.data, "test")
    receipt = json.loads((args.adapter / "training.json").read_bytes())
    expected = {
        "model": MODEL, "revision": REVISION, "runner_sha256": file_hash(Path(__file__)),
        "model_files_sha256": MODEL_FILES, "recipe": TRAINING, "runtime": RUNTIME,
        "system_prompt": SYSTEM_PROMPT, "train_sha256": splits["train"], "validation_sha256": splits["validation"],
        "adapter_sha256": {name: file_hash(args.adapter / name) for name in ADAPTER_FILES},
    }
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise ValueError(f"adapter provenance mismatch: {key}")
    if test_hash != splits["test"]:
        raise ValueError("test bytes changed during split audit")
    prompts = {row["id"]: render(tokenizer, row["question"]) for row in rows}
    here = Path(__file__).parent
    manifest = {
        "model": MODEL, "revision": REVISION, "tokenizer_revision": REVISION, "training": receipt,
        "splits": splits, "environment": environment(), "runtime": RUNTIME,
        "generation": GENERATION, "batch_size": 1, "seed": SEED,
        "system_prompt": SYSTEM_PROMPT, "examples": [], "enable_thinking": False,
        "add_generation_prompt": True, "chat_template_sha256": text_hash(tokenizer.chat_template),
        "decode": {"skip_special_tokens": True, "clean_up_tokenization_spaces": False, "strip": False},
        "source_sha256": {name: file_hash(here / name) for name in ("model.py", "score.py", "audit.py", "data.py")},
        "prompt_sha256": {case_id: text_hash(prompt) for case_id, prompt in prompts.items()},
    }
    return manifest, prompts


def generate(model, tokenizer, prompts, manifest, freeze_hash, condition, dest):
    model.to("mps").eval()
    config = GenerationConfig(**GENERATION)
    torch.mps.synchronize()
    start = time.perf_counter()
    with torch.inference_mode(), dest.open("x", encoding="utf-8") as output:
        for case_id, prompt in prompts.items():
            inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to("mps")
            result = model.generate(**inputs, generation_config=config)[0, inputs.input_ids.size(1):].tolist()
            eos = bool(result) and result[-1] in GENERATION["eos_token_id"]
            if not eos and len(result) != GENERATION["max_new_tokens"]:
                raise ValueError(f"unexpected generation stop for {condition}/{case_id}")
            row = {
                "id": case_id, "condition": condition, "test_sha256": manifest["splits"]["test"],
                "freeze_sha256": freeze_hash, "prompt_sha256": manifest["prompt_sha256"][case_id],
                "text": tokenizer.decode(result, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                "stop_reason": "eos" if eos else "length",
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    torch.mps.synchronize()
    return round(time.perf_counter() - start, 3)


def pair(args, source, tokenizer, manifest, prompts):
    with (args.run / "freeze.json").open("rb") as frozen:
        fcntl.flock(frozen, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen_bytes = frozen.read()
        if frozen_bytes != json_bytes(manifest):
            raise ValueError("freeze differs from the current inputs, adapter, software or protocol")
        if any((args.run / name).exists() for name in ("base.jsonl", "lora.jsonl", "timing.json")):
            raise ValueError("run already has evidence; copy freeze.json into a fresh run directory for a replay")
        digest = hashlib.sha256(frozen_bytes).hexdigest()
        elapsed = {}
        with tempfile.TemporaryDirectory(dir=args.run) as tmp:
            staged = Path(tmp)
            start = time.perf_counter()
            for condition in ("base", "lora"):
                model = load_base(source)
                if condition == "lora":
                    model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True, strict_adapter_check="error")
                elapsed[condition] = generate(model, tokenizer, prompts, manifest, digest, condition,
                                              staged / f"{condition}.jsonl")
                print(f"{condition}: {len(prompts)} responses in {elapsed[condition]} s", flush=True)
                del model
                gc.collect()
                torch.mps.empty_cache()
            timing = {"freeze_sha256": digest, "generation_seconds": elapsed,
                      "pair_seconds_including_model_loads": round(time.perf_counter() - start, 3)}
            (staged / "timing.json").write_bytes(json_bytes(timing))
            for name in ("base.jsonl", "lora.jsonl", "timing.json"):
                os.link(staged / name, args.run / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for verb in ("train", "freeze", "pair"):
        sub = subs.add_parser(verb)
        for name in ("model", "data", "adapter"):
            sub.add_argument("--" + name, required=True, type=Path)
        if verb != "train":
            sub.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise ValueError("the measured recipe requires Apple MPS")
    torch.manual_seed(SEED)
    with snapshot(args.model) as source:
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        if args.command == "train":
            train(args, source, tokenizer)
            return
        manifest, prompts = build_freeze(args, tokenizer)
        if args.command == "freeze":
            args.run.mkdir(parents=True, exist_ok=True)
            # Exclusive creation preserves the identity chosen before the first test answer.
            with (args.run / "freeze.json").open("xb") as out:
                out.write(json_bytes(manifest))
            print("Frozen SHA-256", file_hash(args.run / "freeze.json"))
        else:
            pair(args, source, tokenizer, manifest, prompts)


if __name__ == "__main__":
    main()

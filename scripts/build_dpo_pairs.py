#!/usr/bin/env python3
"""Build DPO preference pairs from the SFT model's own mistakes.

For every training question the SFT model samples a few answers. A sample is a
"rejected" answer when its final number is wrong or when the `Final:` marker is
missing. The reference answer in the SFT format is the "chosen" answer. Questions
that the model answers correctly in every sample produce no pair.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from finance_lora.config import get_nested, load_yaml
from finance_lora.formatting import (
    answer_text,
    apply_chat_template,
    extract_final_answer,
    has_final_marker,
    numeric_match,
    prompt_messages,
    read_jsonl,
    write_jsonl,
)
from finance_lora.modeling import load_causal_lm_with_fallback, load_tokenizer, torch_dtype_from_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample the SFT model and keep wrong answers as DPO negatives.")
    parser.add_argument("--config", default="configs/dpo_base_4b.yaml")
    parser.add_argument("--adapter-path", default=None, help="SFT adapter (defaults to dpo.sft_adapter_path).")
    parser.add_argument("--split-path", default=None, help="Questions to sample on (defaults to data.train_path).")
    parser.add_argument("--output", default=None, help="Defaults to data.pairs_path.")
    parser.add_argument("--limit", type=int, default=3000, help="Number of training questions to sample on.")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--max-pairs-per-question", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--max-prompt-tokens", type=int, default=3072)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard", default="0/1", help="i/n: process only shard i of n (for several GPUs).")
    return parser.parse_args()


def classify(sample: str, reference: Any) -> str:
    """Return 'correct', 'wrong_value' or 'no_final'."""
    if not has_final_marker(sample):
        return "no_final"
    if numeric_match(extract_final_answer(sample), reference):
        return "correct"
    return "wrong_value"


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)

    import torch
    from peft import PeftModel

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    records = read_jsonl(args.split_path or get_nested(config, "data.train_path"))
    rng.shuffle(records)
    if args.limit and args.limit > 0:
        records = records[: args.limit]
    shard_index, shard_count = (int(part) for part in args.shard.split("/"))
    records = records[shard_index::shard_count]

    trust_remote_code = bool(get_nested(config, "model.trust_remote_code", True))
    dtype = torch_dtype_from_name(get_nested(config, "model.dtype", "bf16"))
    model, used_model = load_causal_lm_with_fallback(
        get_nested(config, "model.primary_name"),
        get_nested(config, "model.fallback_name"),
        torch_dtype=dtype,
        trust_remote_code=trust_remote_code,
        device_map="auto",
    )
    tokenizer = load_tokenizer(used_model, trust_remote_code=trust_remote_code)
    adapter = args.adapter_path or get_nested(config, "dpo.sft_adapter_path")
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    pairs: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    for start in range(0, len(records), args.batch_size):
        batch = records[start : start + args.batch_size]
        prompts = [
            apply_chat_template(tokenizer, prompt_messages(r), add_generation_prompt=True, enable_thinking=False)
            for r in batch
        ]
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_prompt_tokens,
            add_special_tokens=False,
        ).to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                num_return_sequences=args.num_samples,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        generated = output_ids[:, inputs["input_ids"].shape[-1] :]
        texts = [t.strip() for t in tokenizer.batch_decode(generated, skip_special_tokens=True)]

        for index, record in enumerate(batch):
            samples = texts[index * args.num_samples : (index + 1) * args.num_samples]
            chosen = answer_text(record)
            rejected: list[tuple[str, str]] = []
            n_correct = 0
            for sample in samples:
                kind = classify(sample, record["answer"])
                stats[f"sample_{kind}"] += 1
                if kind == "correct":
                    n_correct += 1
                elif sample and sample != chosen and sample not in [text for text, _ in rejected]:
                    rejected.append((sample, kind))
            stats["questions"] += 1
            stats["questions_with_pair"] += int(bool(rejected))
            for text, kind in rejected[: args.max_pairs_per_question]:
                stats[f"pair_{kind}"] += 1
                pairs.append(
                    {
                        "id": record["id"],
                        "source": record["source"],
                        "context": record["context"],
                        "question": record["question"],
                        "answer": record["answer"],
                        "chosen": chosen,
                        "rejected": text,
                        "rejected_kind": kind,
                        "correct_samples": n_correct,
                        "num_samples": len(samples),
                    }
                )
        done = start + len(batch)
        if done % (args.batch_size * 25) == 0 or done == len(records):
            print(f"[{done}/{len(records)}] pairs={len(pairs)} {dict(stats)}", flush=True)

    output = Path(args.output or get_nested(config, "data.pairs_path"))
    if shard_count > 1:
        output = output.with_name(f"{output.stem}.shard{shard_index}{output.suffix}")
    write_jsonl(output, pairs)
    total_samples = sum(stats[key] for key in ["sample_correct", "sample_wrong_value", "sample_no_final"])
    summary = {
        "adapter": str(adapter),
        "questions": stats["questions"],
        "questions_with_pair": stats["questions_with_pair"],
        "pairs": len(pairs),
        "sample_accuracy": stats["sample_correct"] / max(total_samples, 1),
        "sample_no_final_rate": stats["sample_no_final"] / max(total_samples, 1),
        "counts": dict(stats),
    }
    with output.with_suffix(".summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {len(pairs)} pairs to {output}")


if __name__ == "__main__":
    main()

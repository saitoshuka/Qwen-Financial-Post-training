#!/usr/bin/env python3
"""How varied are a model's answers to the same question?

For each test question the model samples several answers. The script reports the
average number of distinct final answers and of distinct full outputs per question,
together with the accuracy of the samples.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from finance_lora.config import get_nested, load_yaml
from finance_lora.formatting import (
    apply_chat_template,
    extract_final_answer,
    has_final_marker,
    numeric_match,
    prompt_messages,
    read_jsonl,
)
from finance_lora.modeling import load_causal_lm_with_fallback, load_tokenizer, torch_dtype_from_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure answer diversity under sampling.")
    parser.add_argument("--config", default="configs/sft_base_4b.yaml")
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-prompt-tokens", type=int, default=3072)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="reports")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)

    import torch
    from peft import PeftModel

    torch.manual_seed(args.seed)
    records = read_jsonl(get_nested(config, "data.test_path"))
    random.Random(args.seed).shuffle(records)
    records = records[: args.limit]

    trust_remote_code = bool(get_nested(config, "model.trust_remote_code", True))
    model, used_model = load_causal_lm_with_fallback(
        get_nested(config, "model.primary_name"),
        get_nested(config, "model.fallback_name"),
        torch_dtype=torch_dtype_from_name(get_nested(config, "model.dtype", "bf16")),
        trust_remote_code=trust_remote_code,
        device_map="auto",
    )
    tokenizer = load_tokenizer(used_model, trust_remote_code=trust_remote_code)
    model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    distinct_finals, distinct_outputs, correct, total = [], [], 0, 0
    for start in range(0, len(records), args.batch_size):
        batch = records[start : start + args.batch_size]
        prompts = [
            apply_chat_template(tokenizer, prompt_messages(r), add_generation_prompt=True, enable_thinking=False)
            for r in batch
        ]
        inputs = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True,
            max_length=args.max_prompt_tokens, add_special_tokens=False,
        ).to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens, do_sample=True,
                temperature=args.temperature, top_p=1.0, num_return_sequences=args.num_samples,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
        texts = [
            t.strip()
            for t in tokenizer.batch_decode(output_ids[:, inputs["input_ids"].shape[-1] :], skip_special_tokens=True)
        ]
        for index, record in enumerate(batch):
            samples = texts[index * args.num_samples : (index + 1) * args.num_samples]
            finals = {
                extract_final_answer(s).strip().lower() if has_final_marker(s) else "<none>" for s in samples
            }
            distinct_finals.append(len(finals))
            distinct_outputs.append(len(set(samples)))
            correct += sum(
                has_final_marker(s) and numeric_match(extract_final_answer(s), record["answer"]) for s in samples
            )
            total += len(samples)
        print(f"[{start + len(batch)}/{len(records)}]", flush=True)

    result = {
        "tag": args.tag,
        "questions": len(records),
        "samples_per_question": args.num_samples,
        "temperature": args.temperature,
        "distinct_final_answers": sum(distinct_finals) / len(distinct_finals),
        "distinct_outputs": sum(distinct_outputs) / len(distinct_outputs),
        "sample_accuracy": correct / max(total, 1),
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"diversity_{args.tag}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

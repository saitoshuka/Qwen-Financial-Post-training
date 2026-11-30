#!/usr/bin/env python3
"""GRPO on top of the SFT LoRA adapter, with an automatic reward.

Each step:
  1. sample G answers for each of B training questions with the current policy
  2. score every answer (correct final number, or at least a `Final:` line)
  3. turn rewards into group-relative advantages  A = (r - mean_group) / (std_group + eps)
  4. take one gradient step on  -A * mean_token_logprob(answer)

The policy is updated once per sampled batch, so the importance ratio between the
sampling policy and the updated policy is 1 and the clipped GRPO objective reduces
to this advantage-weighted log-likelihood. Groups in which every answer gets the
same reward carry no signal and are skipped.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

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
from finance_lora.modeling import (
    answer_logp_sums,
    choose_precision,
    freeze_dropout,
    load_causal_lm_with_fallback,
    load_tokenizer,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the SFT LoRA adapter further with GRPO.")
    parser.add_argument("--config", default="configs/grpo_base_4b.yaml")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    return parser.parse_args()


def reward_of(sample: str, reference: Any, format_reward: float) -> tuple[float, bool]:
    """1.0 for a correct final number, a small reward for a well-formed but wrong answer, else 0."""
    if not has_final_marker(sample):
        return 0.0, False
    if numeric_match(extract_final_answer(sample), reference):
        return 1.0, True
    return format_reward, False


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)

    import torch
    from peft import PeftModel

    seed = int(get_nested(config, "grpo.seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)

    steps = int(args.max_steps or get_nested(config, "grpo.steps", 200))
    prompts_per_step = int(get_nested(config, "grpo.prompts_per_step", 4))
    group_size = int(get_nested(config, "grpo.group_size", 8))
    lr = float(get_nested(config, "grpo.learning_rate", 1e-5))
    temperature = float(get_nested(config, "grpo.temperature", 1.0))
    top_p = float(get_nested(config, "grpo.top_p", 1.0))
    max_new_tokens = int(get_nested(config, "grpo.max_new_tokens", 128))
    max_prompt_tokens = int(get_nested(config, "grpo.max_prompt_tokens", 1792))
    format_reward = float(get_nested(config, "grpo.format_reward", 0.1))
    chunk = int(get_nested(config, "grpo.train_chunk_size", 4))
    warmup_steps = int(get_nested(config, "grpo.warmup_steps", 10))
    logging_steps = int(get_nested(config, "grpo.logging_steps", 5))
    save_steps = int(get_nested(config, "grpo.save_steps", 50))
    dynamic_sampling = bool(get_nested(config, "grpo.dynamic_sampling", False))
    max_prompts_per_step = int(get_nested(config, "grpo.max_prompts_per_step", 4 * prompts_per_step))
    output_dir = Path(args.output_dir or get_nested(config, "grpo.output_dir"))
    adapter = args.adapter_path or get_nested(config, "grpo.sft_adapter_path")

    trust_remote_code = bool(get_nested(config, "model.trust_remote_code", True))
    bf16, fp16, torch_dtype = choose_precision(get_nested(config, "model.dtype", "bf16"))
    model, used_model = load_causal_lm_with_fallback(
        get_nested(config, "model.primary_name"),
        get_nested(config, "model.fallback_name"),
        torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
        device_map=None,
    )
    tokenizer = load_tokenizer(used_model, trust_remote_code=trust_remote_code)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    model.print_trainable_parameters()
    if bool(get_nested(config, "grpo.gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    # Dropout stays off so that the policy that samples is the policy that is updated.
    freeze_dropout(model)

    records = read_jsonl(get_nested(config, "data.train_path"))
    random.shuffle(records)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    autocast_dtype = torch.bfloat16 if bf16 else (torch.float16 if fp16 else None)
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return lr * (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, steps - warmup_steps)
        return lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    history: list[dict[str, Any]] = []
    window: dict[str, float] = {}
    cursor = 0
    def sample_group(record: dict[str, Any]) -> dict[str, Any]:
        """Sample group_size answers for one question and score them."""
        prompt = apply_chat_template(
            tokenizer, prompt_messages(record), add_generation_prompt=True, enable_thinking=False
        )
        inputs = tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=max_prompt_tokens, add_special_tokens=False
        ).to(device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=group_size,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
        prompt_ids = inputs["input_ids"][0].tolist()
        answers, rewards, correct, finals = [], [], [], set()
        for row in output_ids[:, inputs["input_ids"].shape[-1] :].tolist():
            answer_ids = []
            for token in row:
                answer_ids.append(token)
                if token == eos_id:
                    break
            text = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
            reward, ok = reward_of(text, record["answer"], format_reward)
            answers.append(answer_ids)
            rewards.append(reward)
            correct.append(ok)
            finals.add(extract_final_answer(text).strip().lower() if has_final_marker(text) else "<none>")
        mean = sum(rewards) / len(rewards)
        std = (sum((r - mean) ** 2 for r in rewards) / len(rewards)) ** 0.5
        return {
            "prompt_ids": prompt_ids, "answers": answers, "rewards": rewards, "correct": correct,
            "distinct": len(finals), "mean": mean, "std": std,
        }

    for step in range(1, steps + 1):
        # ---- 1) sample, one question at a time (keeps one long context in the KV cache).
        # With dynamic sampling, groups whose answers all get the same reward are skipped and
        # further questions are drawn until prompts_per_step informative groups are collected.
        model.config.use_cache = True
        torch.cuda.empty_cache()
        groups: list[dict[str, Any]] = []
        sampled = 0
        rewards_all: list[float] = []
        correct_all: list[bool] = []
        distinct_finals: list[int] = []
        limit = max_prompts_per_step if dynamic_sampling else prompts_per_step
        while sampled < limit:
            record = records[cursor % len(records)]
            cursor += 1
            sampled += 1
            group = sample_group(record)
            rewards_all.extend(group["rewards"])
            correct_all.extend(group["correct"])
            distinct_finals.append(group["distinct"])
            if group["std"] >= 1e-6:
                groups.append(group)
            if dynamic_sampling and len(groups) >= prompts_per_step:
                break
        model.config.use_cache = False

        # ---- 2) and 3) group-relative advantages
        examples: list[tuple[list[int], list[int], float]] = []  # (prompt ids, answer ids, advantage)
        for group in groups:
            for answer_ids, reward in zip(group["answers"], group["rewards"]):
                if answer_ids:
                    examples.append((group["prompt_ids"], answer_ids, (reward - group["mean"]) / (group["std"] + 1e-4)))
        groups_with_signal = len(groups)

        # ---- 4) one policy update
        loss_value = 0.0
        torch.cuda.empty_cache()
        if examples:
            optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(examples), chunk):
                part = examples[start : start + chunk]
                width = max(len(p) + len(a) for p, a, _ in part)
                input_ids = torch.full((len(part), width), pad_id, dtype=torch.long)
                attention = torch.zeros((len(part), width), dtype=torch.long)
                answer_mask = torch.zeros((len(part), width), dtype=torch.bool)
                for row, (prompt_ids, answer_ids, _) in enumerate(part):
                    seq = prompt_ids + answer_ids
                    input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                    attention[row, : len(seq)] = 1
                    answer_mask[row, len(prompt_ids) : len(seq)] = True
                input_ids, attention, answer_mask = input_ids.to(device), attention.to(device), answer_mask.to(device)
                advantages = torch.tensor([adv for _, _, adv in part], dtype=torch.float32, device=device)
                with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                    sums, counts = answer_logp_sums(model, input_ids, attention, answer_mask)
                mean_logps = sums / counts.clamp(min=1)
                loss = -(advantages * mean_logps).sum() / len(examples)
                loss.backward()
                loss_value += float(loss.detach())
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step - 1)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

        stats = {
            "reward": sum(rewards_all) / len(rewards_all),
            "accuracy": sum(correct_all) / len(correct_all),
            "distinct_finals": sum(distinct_finals) / len(distinct_finals),
            "groups_with_signal": groups_with_signal / sampled,
            "prompts_sampled": sampled,
            "loss": loss_value,
        }
        for key, value in stats.items():
            window[key] = window.get(key, 0.0) + value
        if step % logging_steps == 0 or step == steps:
            count = logging_steps if step % logging_steps == 0 else step % logging_steps
            row = {"step": step, **{key: round(value / count, 4) for key, value in window.items()}}
            print(row, flush=True)
            history.append(row)
            window = {}
        if step % save_steps == 0 or step == steps:
            output_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    (output_dir / "base_model.txt").write_text(used_model + "\n", encoding="utf-8")
    with (output_dir / "grpo_log.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "steps": steps,
                "prompts_per_step": prompts_per_step,
                "group_size": group_size,
                "learning_rate": lr,
                "temperature": temperature,
                "format_reward": format_reward,
                "dynamic_sampling": dynamic_sampling,
                "max_prompts_per_step": max_prompts_per_step,
                "sft_adapter": str(adapter),
                "history": history,
            },
            handle,
            indent=2,
        )
    print(f"Saved GRPO adapter to {output_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""DPO on top of the SFT LoRA adapter.

Loss for one pair with prompt x, chosen answer y_w and rejected answer y_l:

    -log sigmoid( beta * [ (log pi(y_w|x) - log pi(y_l|x))
                         - (log pi_ref(y_w|x) - log pi_ref(y_l|x)) ] )

The reference policy pi_ref is the SFT model, and the trained policy pi starts
from the same weights. Because pi_ref is frozen, its log-probabilities are
computed once before training and cached, so only one copy of the model is kept
in GPU memory.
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
from finance_lora.formatting import apply_chat_template, prompt_messages, read_jsonl
from finance_lora.modeling import choose_precision, load_causal_lm_with_fallback, load_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the SFT LoRA adapter further with DPO.")
    parser.add_argument("--config", default="configs/dpo_base_4b.yaml")
    parser.add_argument("--pairs-path", default=None)
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--limit", type=int, default=None, help="Use only the first N pairs (smoke runs).")
    parser.add_argument("--max-steps", type=int, default=None)
    return parser.parse_args()


def encode_pair(tokenizer: Any, pair: dict[str, Any], max_length: int) -> dict[str, list[int]] | None:
    """Tokenize prompt + chosen and prompt + rejected, keeping the prompt identical for both."""
    prompt = apply_chat_template(
        tokenizer, prompt_messages(pair), add_generation_prompt=True, enable_thinking=False
    )
    eos = tokenizer.eos_token or ""
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    chosen_ids = tokenizer(pair["chosen"] + eos, add_special_tokens=False)["input_ids"]
    rejected_ids = tokenizer(pair["rejected"] + eos, add_special_tokens=False)["input_ids"]
    longest = max(len(chosen_ids), len(rejected_ids))
    if longest >= max_length:
        return None
    budget = max_length - longest
    if len(prompt_ids) > budget:
        prompt_ids = prompt_ids[len(prompt_ids) - budget :]
    return {"prompt": prompt_ids, "chosen": chosen_ids, "rejected": rejected_ids}


def make_batch(tokenizer: Any, item: dict[str, list[int]], device: Any) -> dict[str, Any]:
    import torch

    sequences = [item["prompt"] + item["chosen"], item["prompt"] + item["rejected"]]
    prompt_len = len(item["prompt"])
    max_len = max(len(seq) for seq in sequences)
    pad_id = tokenizer.pad_token_id
    input_ids = torch.full((2, max_len), pad_id, dtype=torch.long)
    attention = torch.zeros((2, max_len), dtype=torch.long)
    answer_mask = torch.zeros((2, max_len), dtype=torch.bool)
    for row, seq in enumerate(sequences):
        input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention[row, : len(seq)] = 1
        answer_mask[row, prompt_len : len(seq)] = True
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention.to(device),
        "answer_mask": answer_mask.to(device),
    }


def answer_logps(model: Any, batch: dict[str, Any]) -> Any:
    """Sum of token log-probabilities over the answer part. Returns a tensor [chosen, rejected]."""
    import torch

    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    logps = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
    targets = batch["input_ids"][:, 1:]
    mask = batch["answer_mask"][:, 1:]
    token_logps = logps.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (token_logps * mask).sum(dim=-1)


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)

    import torch
    from peft import PeftModel

    seed = int(get_nested(config, "dpo.seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)

    beta = float(get_nested(config, "dpo.beta", 0.1))
    max_length = int(get_nested(config, "dpo.max_length", 2048))
    lr = float(get_nested(config, "dpo.learning_rate", 2e-5))
    epochs = float(get_nested(config, "dpo.num_train_epochs", 1))
    accum = int(get_nested(config, "dpo.gradient_accumulation_steps", 8))
    warmup_ratio = float(get_nested(config, "dpo.warmup_ratio", 0.05))
    val_fraction = float(get_nested(config, "dpo.val_fraction", 0.05))
    logging_steps = int(get_nested(config, "dpo.logging_steps", 10))
    output_dir = Path(args.output_dir or get_nested(config, "dpo.output_dir"))
    adapter = args.adapter_path or get_nested(config, "dpo.sft_adapter_path")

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
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    model.print_trainable_parameters()

    pairs = read_jsonl(args.pairs_path or get_nested(config, "data.pairs_path"))
    random.shuffle(pairs)
    if args.limit:
        pairs = pairs[: args.limit]
    items = [item for item in (encode_pair(tokenizer, pair, max_length) for pair in pairs) if item]
    print(f"Pairs: {len(pairs)} loaded, {len(items)} kept after length filtering")
    val_size = max(1, int(len(items) * val_fraction)) if len(items) > 20 else 0
    val_items, train_items = items[:val_size], items[val_size:]

    autocast_dtype = torch.bfloat16 if bf16 else (torch.float16 if fp16 else None)

    def forward_logps(item: dict[str, list[int]]) -> Any:
        batch = make_batch(tokenizer, item, device)
        if autocast_dtype is None:
            return answer_logps(model, batch)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype):
            return answer_logps(model, batch)

    # 1) Cache the reference (SFT) log-probabilities before any update.
    model.eval()
    with torch.no_grad():
        for index, item in enumerate(items, start=1):
            item["ref"] = forward_logps(item).tolist()
            if index % 200 == 0 or index == len(items):
                print(f"reference logps [{index}/{len(items)}]", flush=True)

    def dpo_terms(item: dict[str, list[int]]) -> tuple[Any, float]:
        policy = forward_logps(item)
        ref_chosen, ref_rejected = item["ref"]
        margin = (policy[0] - policy[1]) - (ref_chosen - ref_rejected)
        loss = -torch.nn.functional.logsigmoid(beta * margin)
        return loss, float(margin.detach())

    def evaluate(split: list[dict[str, list[int]]]) -> dict[str, float]:
        if not split:
            return {}
        model.eval()
        losses, margins = [], []
        with torch.no_grad():
            for item in split:
                loss, margin = dpo_terms(item)
                losses.append(float(loss))
                margins.append(margin)
        model.train()
        return {
            "val_loss": sum(losses) / len(losses),
            "val_margin": sum(margins) / len(margins),
            "val_pref_acc": sum(m > 0 for m in margins) / len(margins),
        }

    # 2) Train.
    if bool(get_nested(config, "dpo.gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total_steps = math.ceil(len(train_items) * epochs / accum)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return lr * (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    history: list[dict[str, Any]] = []
    start_metrics = evaluate(val_items)
    print(f"step 0 {start_metrics}", flush=True)
    history.append({"step": 0, **start_metrics})

    step, seen = 0, 0
    running_loss, running_margin, running_n = 0.0, 0.0, 0
    order = list(range(len(train_items)))
    optimizer.zero_grad(set_to_none=True)
    while step < total_steps:
        random.shuffle(order)
        for index in order:
            loss, margin = dpo_terms(train_items[index])
            (loss / accum).backward()
            running_loss += float(loss.detach())
            running_margin += margin
            running_n += 1
            seen += 1
            if seen % accum == 0:
                for group in optimizer.param_groups:
                    group["lr"] = lr_at(step)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % logging_steps == 0 or step == total_steps:
                    row = {
                        "step": step,
                        "loss": running_loss / running_n,
                        "margin": running_margin / running_n,
                        "lr": lr_at(step),
                    }
                    print(row, flush=True)
                    history.append(row)
                    running_loss, running_margin, running_n = 0.0, 0.0, 0
                if step >= total_steps:
                    break

    end_metrics = evaluate(val_items)
    print(f"final {end_metrics}", flush=True)
    history.append({"step": step, **end_metrics})

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    (output_dir / "base_model.txt").write_text(used_model + "\n", encoding="utf-8")
    with (output_dir / "dpo_log.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "beta": beta,
                "learning_rate": lr,
                "pairs_train": len(train_items),
                "pairs_val": len(val_items),
                "steps": step,
                "sft_adapter": str(adapter),
                "history": history,
            },
            handle,
            indent=2,
        )
    print(f"Saved DPO adapter to {output_dir}")


if __name__ == "__main__":
    main()

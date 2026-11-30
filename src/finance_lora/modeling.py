from __future__ import annotations

import inspect
from typing import Any


def torch_dtype_from_name(name: str):
    import torch

    normalized = (name or "auto").lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"fp32", "float32"}:
        return torch.float32
    return "auto"


def supports_bf16() -> bool:
    import torch

    return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())


def choose_precision(requested: str) -> tuple[bool, bool, Any]:
    import torch

    requested = (requested or "bf16").lower()
    if requested in {"bf16", "bfloat16"} and supports_bf16():
        return True, False, torch.bfloat16
    if requested in {"bf16", "bfloat16"}:
        return False, True, torch.float16
    if requested in {"fp16", "float16", "half"}:
        return False, True, torch.float16
    return False, False, torch.float32


def load_tokenizer(model_name: str, trust_remote_code: bool = True):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def resolve_model_names(primary_name: str | None, fallback_name: str | None) -> tuple[str | None, str | None]:
    """Let QWEN_FIN_MODEL point to a local directory or another hub id without editing configs."""
    import os

    override = os.environ.get("QWEN_FIN_MODEL")
    if override:
        return override, None
    return primary_name, fallback_name


def load_causal_lm_with_fallback(
    primary_name: str,
    fallback_name: str | None = None,
    *,
    torch_dtype: Any = "auto",
    trust_remote_code: bool = True,
    device_map: str | dict[str, int] | None = "auto",
):
    from transformers import AutoModelForCausalLM

    primary_name, fallback_name = resolve_model_names(primary_name, fallback_name)
    errors: list[str] = []
    for model_name in [primary_name, fallback_name]:
        if not model_name:
            continue
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch_dtype,
                trust_remote_code=trust_remote_code,
                device_map=device_map,
            )
            return model, model_name
        except Exception as exc:  # noqa: BLE001 - include exact failure in CLI output
            errors.append(f"{model_name}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Could not load any causal LM:\n" + "\n".join(errors))


def make_training_arguments(**kwargs):
    from transformers import TrainingArguments

    signature = inspect.signature(TrainingArguments.__init__)
    params = dict(kwargs)
    if "eval_strategy" in params and "eval_strategy" not in signature.parameters:
        params["evaluation_strategy"] = params.pop("eval_strategy")
    if "evaluation_strategy" in params and "evaluation_strategy" not in signature.parameters:
        params["eval_strategy"] = params.pop("evaluation_strategy")
    if "warmup_ratio" in params and "warmup_ratio" not in signature.parameters:
        # transformers >= 5 dropped warmup_ratio; a float warmup_steps below 1 is read as a ratio
        params["warmup_steps"] = float(params.pop("warmup_ratio"))
    return TrainingArguments(**params)


def answer_logp_sums(model: Any, input_ids: Any, attention_mask: Any, answer_mask: Any) -> tuple[Any, Any]:
    """Sum of token log-probabilities over the answer tokens of each row, and the token counts.

    Only the answer positions go through the output layer. Projecting every position onto the
    vocabulary would need several GB for long financial contexts and is not needed here.
    """
    import torch

    causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    pred_mask = answer_mask[:, 1:]
    targets = input_ids[:, 1:][pred_mask]
    if hasattr(causal, "model") and hasattr(causal, "lm_head"):
        hidden = causal.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        logits = causal.lm_head(hidden[:, :-1][pred_mask])
    else:  # generic fallback
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1][pred_mask]
    token_logps = torch.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    rows = torch.arange(input_ids.size(0), device=input_ids.device).unsqueeze(-1).expand_as(pred_mask)[pred_mask]
    sums = torch.zeros(input_ids.size(0), device=input_ids.device, dtype=token_logps.dtype).index_add(0, rows, token_logps)
    return sums, pred_mask.sum(dim=-1)


def freeze_dropout(model: Any) -> None:
    """Keep the model in train mode (needed for gradient checkpointing) with dropout switched off."""
    import torch

    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()

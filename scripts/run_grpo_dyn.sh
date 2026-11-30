#!/bin/bash
# Overnight run: GRPO with dynamic sampling from the same SFT adapter, then evaluation.
#   GPU=0 PY=/path/to/python bash scripts/run_grpo_dyn.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
GPU=${GPU:-0}
OUT=outputs/qwen3-4b-base-sft-grpo-dyn
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p logs reports
echo "===== $(date '+%F %T') GRPO with dynamic sampling on GPU $GPU ====="
[ -s $OUT/grpo_log.json ] || \
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/train_grpo.py --config configs/grpo_dyn_base_4b.yaml > logs/grpo_dyn.log 2>&1
echo "===== $(date '+%F %T') evaluation ====="
[ -s reports/metrics_grpo_dyn.json ] || \
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/evaluate.py --config configs/sft_base_4b.yaml --model-kind lora \
    --adapter-path $OUT --tag grpo_dyn --limit 0 > logs/eval_grpo_dyn.log 2>&1
[ -s reports/diversity_grpo_dyn.json ] || \
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/measure_diversity.py --config configs/sft_base_4b.yaml \
    --adapter-path $OUT --tag grpo_dyn > logs/diversity_grpo_dyn.log 2>&1 || echo "diversity failed"
echo GRPO_DYN_DONE

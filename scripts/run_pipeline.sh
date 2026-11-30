#!/bin/bash
# End-to-end run:
#   data -> base eval -> SFT -> SFT eval -> { GRPO | DPO pairs -> DPO } -> evals -> diversity -> summary
# GRPO and DPO both start from the same SFT adapter and run side by side on two GPUs.
# Each stage is skipped when its output already exists, so the script can be re-run.
#
#   GPUS="0 1" PY=/path/to/python bash scripts/run_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
read -r -a GPU_LIST <<< "${GPUS:-0}"
N=${#GPU_LIST[@]}
GPU_CSV=$(IFS=,; echo "${GPU_LIST[*]}")
A=${GPU_LIST[0]}
B=${GPU_LIST[1]:-$A}
SFT_CFG=${SFT_CFG:-configs/sft_base_4b.yaml}
DPO_CFG=${DPO_CFG:-configs/dpo_base_4b.yaml}
GRPO_CFG=${GRPO_CFG:-configs/grpo_base_4b.yaml}
SFT_OUT=outputs/qwen3-4b-base-sft
DPO_OUT=outputs/qwen3-4b-base-sft-dpo
GRPO_OUT=outputs/qwen3-4b-base-sft-grpo
PAIRS=data/processed/dpo_pairs.jsonl
EVAL_LIMIT=${EVAL_LIMIT:-0}
mkdir -p logs reports

stage() { echo; echo "===== $(date '+%F %T') $* ====="; }
# join <pid...>: wait for background jobs; on one GPU jobs are run one after another instead
join() { for pid in "$@"; do wait "$pid"; done; }
bg() { if [ "$N" -gt 1 ]; then "$@" & LAST=$!; else "$@"; LAST=""; fi; }

evaluate() {  # gpu tag kind [adapter]
  [ -s reports/metrics_$2.json ] && return 0
  if [ -n "${4:-}" ]; then
    CUDA_VISIBLE_DEVICES=$1 $PY scripts/evaluate.py --config $SFT_CFG --model-kind $3 \
      --adapter-path $4 --tag $2 --limit $EVAL_LIMIT > logs/eval_$2.log 2>&1
  else
    CUDA_VISIBLE_DEVICES=$1 $PY scripts/evaluate.py --config $SFT_CFG --model-kind $3 \
      --tag $2 --limit $EVAL_LIMIT > logs/eval_$2.log 2>&1
  fi
}
diversity() {  # gpu tag adapter
  [ -s reports/diversity_$2.json ] && return 0
  # auxiliary measurement: a failure here must not stop the main runs
  CUDA_VISIBLE_DEVICES=$1 $PY scripts/measure_diversity.py --config $SFT_CFG \
    --adapter-path $3 --tag $2 > logs/diversity_$2.log 2>&1 || echo "diversity $2 failed, see logs/diversity_$2.log"
}
grpo_line() {  # gpu
  [ -s $GRPO_OUT/grpo_log.json ] || \
    CUDA_VISIBLE_DEVICES=$1 $PY scripts/train_grpo.py --config $GRPO_CFG > logs/grpo.log 2>&1
  evaluate $1 grpo lora $GRPO_OUT
  diversity $1 grpo $GRPO_OUT
}
dpo_line() {  # gpu
  [ -s $PAIRS ] || \
    CUDA_VISIBLE_DEVICES=$1 $PY scripts/build_dpo_pairs.py --config $DPO_CFG > logs/pairs.log 2>&1
  [ -s $DPO_OUT/dpo_log.json ] || \
    CUDA_VISIBLE_DEVICES=$1 $PY scripts/train_dpo.py --config $DPO_CFG > logs/dpo.log 2>&1
  evaluate $1 dpo lora $DPO_OUT
  diversity $1 dpo $DPO_OUT
}

stage "1. data"
[ -s data/processed/finance_qa_test.jsonl ] || $PY scripts/prepare_data.py

stage "2. base evaluation, 3. SFT"
if [ ! -s $SFT_OUT/adapter_model.safetensors ]; then
  evaluate $A base base            # finishes before training takes the GPUs
  ACCUM=$(( 8 / N )); [ $ACCUM -lt 1 ] && ACCUM=1
  if [ $N -gt 1 ]; then
    CUDA_VISIBLE_DEVICES=$GPU_CSV $PY -m torch.distributed.run --nproc_per_node $N \
      scripts/train_lora.py --config $SFT_CFG --grad-accum $ACCUM > logs/sft.log 2>&1
  else
    CUDA_VISIBLE_DEVICES=$A $PY scripts/train_lora.py --config $SFT_CFG > logs/sft.log 2>&1
  fi
fi
evaluate $A base base

stage "4. SFT evaluation"
bg evaluate $A sft lora $SFT_OUT; P1=$LAST
bg diversity $B sft $SFT_OUT; P2=$LAST
join $P1 $P2

stage "5. GRPO on GPU $A, DPO on GPU $B"
bg grpo_line $A; P1=$LAST
bg dpo_line $B; P2=$LAST
join $P1 $P2

stage "6. summary"
$PY scripts/summarize_results.py --tags base sft dpo grpo
for f in reports/diversity_*.json; do cat "$f"; echo; done
echo PIPELINE_DONE

#!/bin/bash
# End-to-end run: data -> base eval -> SFT -> eval -> DPO pairs -> DPO -> eval -> summary.
# Each stage is skipped when its output already exists, so the script can be re-run.
#
#   GPUS="0 1 2" PY=/path/to/python bash scripts/run_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
read -r -a GPU_LIST <<< "${GPUS:-0}"
N=${#GPU_LIST[@]}
GPU_CSV=$(IFS=,; echo "${GPU_LIST[*]}")
SFT_CFG=${SFT_CFG:-configs/sft_base_4b.yaml}
DPO_CFG=${DPO_CFG:-configs/dpo_base_4b.yaml}
SFT_OUT=outputs/qwen3-4b-base-sft
DPO_OUT=outputs/qwen3-4b-base-sft-dpo
PAIRS=data/processed/dpo_pairs.jsonl
EVAL_LIMIT=${EVAL_LIMIT:-0}
mkdir -p logs reports

stage() { echo; echo "===== $(date '+%F %T') $* ====="; }

stage "1. data"
[ -s data/processed/finance_qa_test.jsonl ] || $PY scripts/prepare_data.py

stage "2. base evaluation"
if [ ! -s reports/metrics_base.json ]; then
  CUDA_VISIBLE_DEVICES=${GPU_LIST[0]} $PY scripts/evaluate.py --config $SFT_CFG \
    --model-kind base --tag base --limit $EVAL_LIMIT > logs/eval_base.log 2>&1 &
  BASE_EVAL_PID=$!
fi

stage "3. SFT"
if [ ! -s $SFT_OUT/adapter_model.safetensors ]; then
  # wait for the base evaluation first when it shares a GPU with training
  [ -n "${BASE_EVAL_PID:-}" ] && wait $BASE_EVAL_PID && unset BASE_EVAL_PID
  ACCUM=$(( 8 / N )); [ $ACCUM -lt 1 ] && ACCUM=1
  if [ $N -gt 1 ]; then
    CUDA_VISIBLE_DEVICES=$GPU_CSV $PY -m torch.distributed.run --nproc_per_node $N \
      scripts/train_lora.py --config $SFT_CFG --grad-accum $ACCUM > logs/sft.log 2>&1
  else
    CUDA_VISIBLE_DEVICES=$GPU_CSV $PY scripts/train_lora.py --config $SFT_CFG > logs/sft.log 2>&1
  fi
fi
[ -n "${BASE_EVAL_PID:-}" ] && wait $BASE_EVAL_PID

stage "4. SFT evaluation and 5. DPO pairs"
if [ ! -s reports/metrics_sft.json ]; then
  CUDA_VISIBLE_DEVICES=${GPU_LIST[0]} $PY scripts/evaluate.py --config $SFT_CFG \
    --model-kind lora --adapter-path $SFT_OUT --tag sft --limit $EVAL_LIMIT > logs/eval_sft.log 2>&1 &
  SFT_EVAL_PID=$!
fi
if [ ! -s $PAIRS ]; then
  if [ $N -gt 1 ]; then
    PIDS=()
    for (( i = 1; i < N; i++ )); do
      CUDA_VISIBLE_DEVICES=${GPU_LIST[$i]} $PY scripts/build_dpo_pairs.py --config $DPO_CFG \
        --shard $(( i - 1 ))/$(( N - 1 )) > logs/pairs_$i.log 2>&1 &
      PIDS+=($!)
    done
    for pid in "${PIDS[@]}"; do wait $pid; done
    if [ $N -gt 2 ]; then cat data/processed/dpo_pairs.shard*.jsonl > $PAIRS; fi
  else
    [ -n "${SFT_EVAL_PID:-}" ] && wait $SFT_EVAL_PID && unset SFT_EVAL_PID
    CUDA_VISIBLE_DEVICES=${GPU_LIST[0]} $PY scripts/build_dpo_pairs.py --config $DPO_CFG > logs/pairs.log 2>&1
  fi
fi
[ -n "${SFT_EVAL_PID:-}" ] && wait $SFT_EVAL_PID
wc -l $PAIRS

stage "6. DPO"
[ -s $DPO_OUT/adapter_model.safetensors ] || \
  CUDA_VISIBLE_DEVICES=${GPU_LIST[0]} $PY scripts/train_dpo.py --config $DPO_CFG > logs/dpo.log 2>&1

stage "7. DPO evaluation"
[ -s reports/metrics_dpo.json ] || \
  CUDA_VISIBLE_DEVICES=${GPU_LIST[0]} $PY scripts/evaluate.py --config $SFT_CFG \
    --model-kind lora --adapter-path $DPO_OUT --tag dpo --limit $EVAL_LIMIT > logs/eval_dpo.log 2>&1

stage "8. summary"
$PY scripts/summarize_results.py
echo PIPELINE_DONE

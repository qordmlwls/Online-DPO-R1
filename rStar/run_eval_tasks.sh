#!/usr/bin/env bash
set -euo pipefail

source /opt/conda/etc/profile.d/conda.sh || true
eval "$(conda shell.bash hook)"

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

SCRATCH_ROOT="${SCRATCH:-/scratch/euijin1}"
RUN_DIR="${RUN_DIR:-$SCRATCH_ROOT/rstar-eval/manual-$(date +%Y%m%d-%H%M%S)}"
CONDA_ENVS_PATH="${CONDA_ENVS_PATH:-$SCRATCH_ROOT/conda/envs}"
RSTar_ENV="$CONDA_ENVS_PATH/rstar"

CLI_MODEL="${1:-}"

MODEL_DIR_ENV="${MODEL_DIR:-${MODEL:-}}"

if [[ -n "$CLI_MODEL" ]]; then
  MODEL_DIR_ENV="$CLI_MODEL"
fi

if [[ -z "$MODEL_DIR_ENV" ]]; then
  echo "[ERROR] MODEL or MODEL_DIR must be provided (either env var or first CLI arg)." >&2
  exit 1
fi

DEFAULT_TASKS="math500 aime2024 amc23 olympiadbench"
TASKS="${TASKS:-$DEFAULT_TASKS}"
DEVICE_INDEX="${DEVICE:-0}"

mkdir -p "$RUN_DIR"

resolve_path() {
  local input="$1"
  if [[ "$input" == /* ]]; then
    printf '%s\n' "$input"
  else
    printf '%s\n' "$SCRIPT_DIR/$input"
  fi
}

MODEL_PATH="$(resolve_path "$MODEL_DIR_ENV")"

if [[ ! -d "$MODEL_PATH" ]]; then
  echo "[ERROR] Expected model directory at $MODEL_PATH" >&2
  exit 1
fi

export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$RUN_DIR/.cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$RUN_DIR/.cache/pip}"
export HF_HOME="${HF_HOME:-$RUN_DIR/hf}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export WANDB_MODE=offline
export WANDB_DISABLED=true
export WANDB_DIR="${WANDB_DIR:-$RUN_DIR/wandb}"
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_NO_AUDIO=1
export PYTORCH_CUDA_ALLOC_CONF="backend:native,max_split_size_mb:256"

mkdir -p "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$HF_DATASETS_CACHE" \
         "$HUGGINGFACE_HUB_CACHE" "$TRANSFORMERS_CACHE" "$WANDB_DIR"

conda activate "$RSTar_ENV"

export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=0
export NCCL_P2P_LEVEL=NVL
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export NCCL_BLOCKING_WAIT=0
export FLASH_ATTENTION_DETERMINISTIC=1
export MASTER_ADDR="${MASTER_ADDR:-localhost}"
export MASTER_PORT="${MASTER_PORT:-1939}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$DEVICE_INDEX}"

LOG_FILE="$RUN_DIR/eval.log"
mkdir -p "$(dirname "$LOG_FILE")"

cat <<INFO | tee "$LOG_FILE"
[INFO] Using GPU device index: $CUDA_VISIBLE_DEVICES
[INFO] Model dir: $MODEL_PATH
[INFO] Tasks: $TASKS
[INFO] Logs: $LOG_FILE
INFO

evaluate_task() {
  local task="$1"
  echo "[INFO] ===== Evaluating task: $task =====" | tee -a "$LOG_FILE"
  python eval.py \
    --model "$MODEL_PATH" \
    --device "$DEVICE_INDEX" \
    --task "$task" | tee -a "$LOG_FILE"

  local output_file="$MODEL_PATH/${task}.jsonl"
  if [[ -f "$output_file" ]]; then
    python eval_output.py --file_path "$output_file" | tee -a "$LOG_FILE"
  else
    echo "[WARN] Expected output file not found: $output_file" | tee -a "$LOG_FILE"
  fi
}

for task in $TASKS; do
  evaluate_task "$task"
done

echo "[INFO] Evaluation complete. Results stored under $MODEL_PATH and logs at $LOG_FILE" | tee -a "$LOG_FILE"

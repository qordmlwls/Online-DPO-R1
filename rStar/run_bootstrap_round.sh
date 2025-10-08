#!/usr/bin/env bash
set -euo pipefail

source /opt/conda/etc/profile.d/conda.sh || true
eval "$(conda shell.bash hook)"

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

SCRATCH_ROOT="${SCRATCH:-/scratch/euijin1}"
RUN_DIR="${RUN_DIR:-$SCRATCH_ROOT/rstar-bootstrap/manual-$(date +%Y%m%d-%H%M%S)}"
CONDA_ENVS_PATH="${CONDA_ENVS_PATH:-$SCRATCH_ROOT/conda/envs}"
RSTar_ENV="$CONDA_ENVS_PATH/rstar"
MODEL_DIR="${MODEL_DIR:-/scratch/euijin1/model/rstar-sft-qwen25m15b}"
CFG="${CFG:-config/sample_mcts.yaml}"
QAF="${QAF:-$SCRATCH_ROOT/hf/datasets/numia_prompt_dpo1_bootstrap.json}"

mkdir -p "$RUN_DIR"

resolve_path() {
  local input="$1"
  if [[ "$input" == /* ]]; then
    printf '%s\n' "$input"
  else
    printf '%s\n' "$SCRIPT_DIR/$input"
  fi
}

if [[ -z "$QAF" ]]; then
  echo "[ERROR] QAF is not set. Export QAF to the training set path." >&2
  exit 1
fi

CFG_PATH="$(resolve_path "$CFG")"
QAF_PATH="$(resolve_path "$QAF")"
MODEL_PATH="$(resolve_path "$MODEL_DIR")"

if [[ ! -f "$CFG_PATH" ]]; then
  echo "[ERROR] Expected config file at $CFG_PATH" >&2
  exit 1
fi
if [[ ! -f "$QAF_PATH" ]]; then
  echo "[ERROR] Expected training set at $QAF_PATH" >&2
  exit 1
fi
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

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
LOG_FILE="$RUN_DIR/bootstrap.log"

mkdir -p "$(dirname "$LOG_FILE")"

cat <<INFO
[INFO] Using GPUs: $CUDA_VISIBLE_DEVICES
[INFO] Model dir: $MODEL_PATH
[INFO] Train set: $QAF_PATH
[INFO] Config: $CFG_PATH
[INFO] Logs: $LOG_FILE
INFO

export CUDA_VISIBLE_DEVICES

CMD=(python main.py \
  --qaf "$QAF_PATH" \
  --custom_cfg "$CFG_PATH" \
  --model_dir "$MODEL_PATH")
if (( "$#" )); then
  CMD+=("$@")
fi

"${CMD[@]}" | tee "$LOG_FILE"

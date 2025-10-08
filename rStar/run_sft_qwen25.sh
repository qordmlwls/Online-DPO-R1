#!/usr/bin/env bash
set -euo pipefail

# Load conda within the container
source /opt/conda/etc/profile.d/conda.sh || true
eval "$(conda shell.bash hook)"

# Paths default to SCRATCH but can be overridden
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

SCRATCH_ROOT="${SCRATCH:-/scratch/euijin1}"
RUN_DIR="${RUN_DIR:-$SCRATCH_ROOT/rstar-sft/manual-$(date +%Y%m%d-%H%M%S)}"
CONDA_ENVS_PATH="${CONDA_ENVS_PATH:-$SCRATCH_ROOT/conda/envs}"
RSTar_ENV="$CONDA_ENVS_PATH/rstar"
MODEL_PATH="${MODEL_PATH:-/scratch/euijin1/model/Qwen2.5-1.5B}"
DATA_PATH="${DATA_PATH:-/scratch/euijin1/hf/datasets/rstar_sft/rstar_sft.json}"
OUTPUT_DIR="${OUTPUT_DIR:-/scratch/euijin1/model/rstar-sft-qwen25m15b}"

mkdir -p "$RUN_DIR" "$OUTPUT_DIR"

# Prefer Slurm-provided GPU list but fall back to 0-3 for local runs
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
IFS=',' read -r -a GPU_LIST <<< "$CUDA_VISIBLE_DEVICES"
WORLD_SIZE=${#GPU_LIST[@]}
if (( WORLD_SIZE < 1 )); then
  echo "[ERROR] No GPUs detected via CUDA_VISIBLE_DEVICES." >&2
  exit 1
fi

# Route caches to the run directory to keep compute nodes writable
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

# Activate the training environment bundled in the SIF
conda activate "$RSTar_ENV"

# NCCL / distributed settings tuned for single-node training
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=0
export NCCL_P2P_LEVEL=NVL
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export NCCL_BLOCKING_WAIT=0
export TORCH_NCCL_BLOCKING_WAIT=0
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_SHOW_CPP_STACKTRACES=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export FLASH_ATTENTION_DETERMINISTIC=1
export MASTER_ADDR="${MASTER_ADDR:-localhost}"
export MASTER_PORT="${MASTER_PORT:-1939}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"

if [[ ! -d "$MODEL_PATH" ]]; then
  echo "[ERROR] Expected model directory at $MODEL_PATH" >&2
  exit 1
fi
if [[ ! -f "$DATA_PATH" ]]; then
  echo "[ERROR] Expected dataset file at $DATA_PATH" >&2
  exit 1
fi

LOG_FILE="$RUN_DIR/sft_train.log"

echo "[INFO] Using GPUs: $CUDA_VISIBLE_DEVICES"
echo "[INFO] Model path: $MODEL_PATH"
echo "[INFO] Dataset path: $DATA_PATH"
echo "[INFO] Output dir: $OUTPUT_DIR"
echo "[INFO] Logs: $LOG_FILE"

export CUDA_VISIBLE_DEVICES

torchrun --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT" \
  --nproc_per_node "$WORLD_SIZE" train/train_SFT.py \
  --model_name_or_path "$MODEL_PATH" \
  --data_path "$DATA_PATH" \
  --data_length 10000000 \
  --bf16 True \
  --output_dir "$OUTPUT_DIR" \
  --num_train_epochs 2 \
  --per_device_train_batch_size 4 \
  --per_device_eval_batch_size 4 \
  --gradient_accumulation_steps 4 \
  --evaluation_strategy "no" \
  --save_strategy "steps" \
  --save_steps 10000 \
  --save_total_limit 2 \
  --learning_rate 7e-6 \
  --weight_decay 0.1 \
  --warmup_ratio 0 \
  --lr_scheduler_type "linear" \
  --logging_steps 1 \
  --fsdp "full_shard auto_wrap" \
  --fsdp_config config/fsdp_qwen25.json \
  --attn_impl flash_attention_2 \
| tee "$LOG_FILE"

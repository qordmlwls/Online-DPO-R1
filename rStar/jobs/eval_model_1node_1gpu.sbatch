#!/bin/bash
#SBATCH --job-name=rstar-eval
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --time=1-00:00:00
#SBATCH --chdir=/home/euijin1/work/Online-DPO-R1
#SBATCH --output=/scratch/euijin1/slurm/%x-%j.out
# #SBATCH --account=def-jjin5
# #SBATCH -p compute

set -euo pipefail

module purge
module load StdEnv/2023 cuda/12.6 apptainer/1.3.5

SIF="$SCRATCH/containers/online-dpo-cu12.4.sif"
SCRATCH_ROOT="${SCRATCH:-/scratch/euijin1}"

CLI_MODEL="${1:-}"

DEFAULT_MODEL_DIR="/scratch/euijin1/model/rstar-sft-qwen25m15b"

MODEL_DIR_HOST="$DEFAULT_MODEL_DIR"

if [[ -n "${MODEL_DIR:-}" ]]; then
  MODEL_DIR_HOST="$MODEL_DIR"
fi

if [[ -n "${MODEL:-}" ]]; then
  MODEL_DIR_HOST="$MODEL"
fi

if [[ -n "$CLI_MODEL" ]]; then
  MODEL_DIR_HOST="$CLI_MODEL"
fi

if [[ "$MODEL_DIR_HOST" != /* ]]; then
  MODEL_DIR_HOST="/home/euijin1/work/Online-DPO-R1/rStar/$MODEL_DIR_HOST"
fi

if [[ ! -d "$MODEL_DIR_HOST" ]]; then
  echo "[ERROR] Model directory not found at $MODEL_DIR_HOST" >&2
  exit 1
fi

RUN_DIR="$SCRATCH_ROOT/rstar-eval/${SLURM_JOB_ID}"
mkdir -p "$RUN_DIR" "$RUN_DIR/home" "$SCRATCH/slurm"

export APPTAINERENV_CONDA_ENVS_PATH="$SCRATCH/conda/envs"
export APPTAINERENV_CONDA_PKGS_DIRS="$SCRATCH/conda/pkgs"
export APPTAINERENV_XDG_CACHE_HOME="$RUN_DIR/.cache"
export APPTAINERENV_PIP_CACHE_DIR="$RUN_DIR/.cache/pip"
export APPTAINERENV_HF_HOME="$RUN_DIR/hf"
export APPTAINERENV_HF_DATASETS_CACHE="$RUN_DIR/hf/datasets"
export APPTAINERENV_HUGGINGFACE_HUB_CACHE="$RUN_DIR/hf/hub"
export APPTAINERENV_TRANSFORMERS_CACHE="$RUN_DIR/hf/transformers"
export APPTAINERENV_WANDB_DIR="$RUN_DIR/wandb"
export APPTAINERENV_WANDB_MODE=offline
export APPTAINERENV_WANDB_DISABLED=true
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
export APPTAINERENV_TRANSFORMERS_NO_AUDIO=1
export APPTAINERENV_PYTORCH_CUDA_ALLOC_CONF="backend:native,max_split_size_mb:256"
export APPTAINERENV_RUN_DIR="$RUN_DIR"
export APPTAINERENV_MODEL_DIR="$MODEL_DIR_HOST"
export APPTAINERENV_MODEL="$MODEL_DIR_HOST"
export APPTAINERENV_DEVICE=0
export APPTAINERENV_CUDA_VISIBLE_DEVICES=0
export APPTAINERENV_MASTER_PORT="${MASTER_PORT:-1939}"
export APPTAINERENV_MASTER_ADDR="${MASTER_ADDR:-localhost}"
export APPTAINERENV_GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export APPTAINERENV_NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"

if [[ -n "${TASKS:-}" ]]; then
  export APPTAINERENV_TASKS="$TASKS"
fi

echo "[INFO] RUN_DIR=$RUN_DIR"
echo "[INFO] SIF=$SIF"
echo "[INFO] MODEL_DIR=$MODEL_DIR_HOST"

printf '[INFO] %s\n' "$(/bin/date '+%Y-%m-%d %H:%M:%S')"

apptainer exec --nv --cleanenv \
  --home "$RUN_DIR/home" \
  -B "$SCRATCH:$SCRATCH" \
  -B "$HOME:/hosthome:ro" \
  "$SIF" bash -lc '
    set -euo pipefail
    CODE_DIR="/hosthome/work/Online-DPO-R1/rStar"
    cd "$CODE_DIR"
    bash run_eval_tasks.sh
  '

#!/bin/bash
#SBATCH --job-name=rstar-sft-qwen25
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --time=1-00:00:00
#SBATCH --chdir=/home/euijin1/work/Online-DPO-R1
#SBATCH --output=/scratch/euijin1/slurm/%x-%j.out
# #SBATCH --account=def-jjin5
# #SBATCH -p compute

set -euo pipefail

module purge
module load StdEnv/2023 cuda/12.6 apptainer/1.3.5

SIF="$SCRATCH/containers/online-dpo-cu12.4.sif"

RUN_DIR="$SCRATCH/rstar-sft/${SLURM_JOB_ID}"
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
export APPTAINERENV_MODEL_PATH="/scratch/euijin1/model/Qwen2.5-1.5B"
export APPTAINERENV_DATA_PATH="/scratch/euijin1/hf/datasets/rstar_sft/rstar_sft.json"
export APPTAINERENV_OUTPUT_DIR="/scratch/euijin1/model/rstar-sft-qwen25m15b"

mkdir -p \
  "$RUN_DIR/.cache" "$RUN_DIR/.cache/pip" "$RUN_DIR/hf/datasets" \
  "$RUN_DIR/hf/hub" "$RUN_DIR/hf/transformers" "$RUN_DIR/wandb"

echo "[INFO] RUN_DIR=$RUN_DIR"
echo "[INFO] SIF=$SIF"

printf '[INFO] %s\n' "$(/bin/date '+%Y-%m-%d %H:%M:%S')"

apptainer exec --nv --cleanenv \
  --home "$RUN_DIR/home" \
  -B "$SCRATCH:$SCRATCH" \
  -B "$HOME:/hosthome:ro" \
  "$SIF" bash -lc '
    set -euo pipefail
    CODE_DIR="/hosthome/work/Online-DPO-R1/rStar"
    cd "$CODE_DIR"
    bash run_sft_qwen25.sh
  '

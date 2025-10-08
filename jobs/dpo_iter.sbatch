#!/bin/bash
#SBATCH --job-name=dpo-iter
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

# one run folder per job id on $SCRATCH (writable on compute nodes)
RUN_DIR="$SCRATCH/online-dpo/${SLURM_JOB_ID}"
mkdir -p "$RUN_DIR" "$SCRATCH/slurm"

# pass caches to container (as env seen inside)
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
export APPTAINERENV_DATASET_ROOT="$SCRATCH/hf/datasets"
export APPTAINERENV_HUMANEVAL_DATASET_PATH="$SCRATCH/hf/datasets/openai_humaneval"

echo "[INFO] RUN_DIR=$RUN_DIR"
echo "[INFO] SIF=$SIF"

# Use --home to make HOME writable *inside* the container
# Mount host $HOME read-only at /hosthome so we can still access the repo.
apptainer exec --nv --cleanenv \
  --home "$RUN_DIR/home" \
  -B "$SCRATCH:$SCRATCH" \
  -B "$HOME:/hosthome:ro" \
  "$SIF" bash -lc '
    set -euo pipefail
    mkdir -p "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$HF_DATASETS_CACHE" \
             "$HUGGINGFACE_HUB_CACHE" "$TRANSFORMERS_CACHE" "$WANDB_DIR" "$HOME"

    CODE_DIR="/hosthome/work/Online-DPO-R1"
    cd "$CODE_DIR"

    # Call with bash to avoid executable-bit issues
    bash run_iter_dpo.sh
  '

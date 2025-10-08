#!/usr/bin/env bash
set -euo pipefail

# --- Conda from the image ---
source /opt/conda/etc/profile.d/conda.sh || true
eval "$(conda shell.bash hook)"

# --- Paths (all writable) ---
SCRATCH="${SCRATCH:-/scratch/euijin1}"
RUN_DIR="${RUN_DIR:-$SCRATCH/online-dpo/manual-$(date +%Y%m%d-%H%M%S)}"
CONDA_ENVS_PATH="${CONDA_ENVS_PATH:-$SCRATCH/conda/envs}"
VLLM_ENV="$CONDA_ENVS_PATH/vllm"
RLH_ENV="$CONDA_ENVS_PATH/rlhflow"

mkdir -p "$RUN_DIR"

# --- Caches/logs entirely on $SCRATCH ---
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$RUN_DIR/.cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$RUN_DIR/.cache/pip}"
export HF_HOME="${HF_HOME:-$RUN_DIR/hf}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_NO_AUDIO=1

# --- W&B fully offline ---
export WANDB_MODE=offline
export WANDB_DISABLED=true
export WANDB_DIR="${WANDB_DIR:-$RUN_DIR/wandb}"

mkdir -p "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$HF_DATASETS_CACHE" \
         "$HUGGINGFACE_HUB_CACHE" "$TRANSFORMERS_CACHE" "$WANDB_DIR"

# Make sure our local alignment-handbook sources override any installed copy.
export PYTHONPATH="$(pwd)/alignment-handbook/src:${PYTHONPATH:-}"

# --- Local dataset mirror on $SCRATCH ---
DATASET_ROOT="${DATASET_ROOT:-$SCRATCH/hf/datasets}"
if [[ ! -d "$DATASET_ROOT" ]]; then
  echo "[ERROR] Expected dataset root $DATASET_ROOT (set DATASET_ROOT if different)." >&2
  exit 1
fi
export DATASET_ROOT

HUMANEVAL_DATASET_PATH_DEFAULT="$DATASET_ROOT/openai_humaneval"
if [[ -z "${HUMANEVAL_DATASET_PATH:-}" ]]; then
  HUMANEVAL_DATASET_PATH="$HUMANEVAL_DATASET_PATH_DEFAULT"
fi
if [[ -d "$HUMANEVAL_DATASET_PATH" ]]; then
  export HUMANEVAL_DATASET_PATH
else
  echo "[WARN] HUMANEVAL dataset not found at $HUMANEVAL_DATASET_PATH. " \
       "Set HUMANEVAL_DATASET_PATH or mirror openai_humaneval locally." >&2
fi

# --- GPUs from Slurm/Apptainer ---
IFS=',' read -r -a CUDA_DEVICES <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
NUM_GPUS=${#CUDA_DEVICES[@]}
my_world_size=$NUM_GPUS

echo "[INFO] GPUs: ${CUDA_DEVICES[*]}"
echo "[INFO] RUN_DIR: $RUN_DIR"

# --- Model & IO roots ---
initial_model="/scratch/euijin1/model/rstar-sft-qwen25m15b"   # your local model dir
base_path="$RUN_DIR/iter_dpo_numia_rule_reward"
mkdir -p "$base_path"
iteration_prefix="Train"
best_of_k=8

nth_cuda() { echo "${CUDA_DEVICES[$1]}"; }

run_iteration () {
  local iteration_name="$1"          # e.g., Qwen_numia_iter1
  local model_path="$2"              # path or HF id
  local dataset_spec="$3"            # usually a local path under DATASET_ROOT
  local out_prefix="$4"              # "$base_path/Train1_Qwen_numia_iter1"

  # IMPORTANT: add a separator so shard 0 is suffix "_0.json" (not "...iter10.json")
  local gen_prefix="${out_prefix}_"
  local merged_json="${out_prefix}_data.jsonl"
  local labeled_json="${out_prefix}_reward.json"
  local train_out_dir="$RUN_DIR/${iteration_name}"
  local cfg_path="$RUN_DIR/${iteration_name}_dpo_config.yaml"

  echo "[ITER] $iteration_name  model=$model_path"
  mkdir -p "$train_out_dir"

  # ---------- Generation ----------
  conda activate "$VLLM_ENV"

  for (( i=0; i<NUM_GPUS; i++ )); do
    dev="$(nth_cuda $i)"
    CUDA_VISIBLE_DEVICES="$dev" \
    python ./generation/gen_hf.py \
      --model_name_or_path "$model_path" \
      --dataset_name_or_path "$dataset_spec" \
      --output_dir "$gen_prefix" \
      --K "$best_of_k" \
      --temperature 1.0 \
      --local_index "$i" \
      --my_world_size "$my_world_size" \
      > "${gen_prefix}gen_gpu${i}.log" 2>&1 &
  done
  wait

  # quick sanity: list shards
  echo "[GEN] Looking for shards:"
  ls -lh ${gen_prefix}*.json || true

  python ./generation/merge_data.py \
    --base_path "$gen_prefix" \
    --output_dir "$merged_json" \
    --num_datasets "$NUM_GPUS"

  python reward_labeling.py \
    --dataset_name_or_path "$merged_json" \
    --output_dir "$labeled_json"

  # ---------- DPO ----------
  conda activate "$RLH_ENV"

  # Trim over-length samples before launching Accelerate
  max_total_tokens=4096
  python - "$model_path" "$labeled_json" "$max_total_tokens" <<'PY'
import json
import sys
from transformers import AutoTokenizer

model_path = sys.argv[1]
input_path = sys.argv[2]
threshold = int(sys.argv[3])

tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)

with open(input_path) as f:
    records = json.load(f)

kept = []
dropped = 0
for row in records:
    prompt = row["prompt"]
    responses = row["responses"]
    if any(len(tokenizer(prompt + resp, add_special_tokens=False)["input_ids"]) > threshold for resp in responses):
        dropped += 1
    else:
        kept.append(row)

with open(input_path, "w") as f:
    json.dump(kept, f)

print(f"[FILTER] removed {dropped} samples longer than {threshold} tokens; kept {len(kept)}", flush=True)
PY

  cat > "$cfg_path" <<EOT
run_name: ${iteration_name}
output_dir: ${train_out_dir}
model_name_or_path: ${model_path}
ref_model: ${model_path}
learning_rate: 5.0e-7
num_train_epochs: 2
logging_steps: 2
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
do_train: true
do_eval: true
eval_steps: 10000
choose_type: max_min
train_dir: ${labeled_json}
eval_dir: ${labeled_json}
loss_type: sigmoid
lr_scheduler_type: cosine
max_length: 4096
max_prompt_length: 1000
eval_strategy: steps
bf16: true
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: 16
report_to: none
label_smoothing: 0.1
eot_token: <|im_end|>
EOT

  export CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${CUDA_DEVICES[*]}")"
  export MASTER_PORT=$(( ( RANDOM % 30000 ) + 20000 ))

  accelerate launch --config_file ./configs/zero3.yaml \
    dpo_iteration/run_dpo.py "$cfg_path"

  if [[ -d "${train_out_dir}/final_checkpoint" ]]; then
    for artifact in added_tokens.json merges.txt vocab.json tokenizer.json tokenizer_config.json special_tokens_map.json generation_config.json config.json; do
      src_path="${train_out_dir}/${artifact}"
      dest_path="${train_out_dir}/final_checkpoint/${artifact}"
      if [[ -f "$src_path" ]]; then
        cp -f "$src_path" "$dest_path"
      fi
    done

    shopt -s nullglob
    for weight in "${train_out_dir}"/model*.safetensors*; do
      cp -f "$weight" "${train_out_dir}/final_checkpoint/$(basename "$weight")"
    done
    shopt -u nullglob
  fi
}

# ===== main loop (start small; change 1..9 when ready) =====
for i in {1..9}; do
  iteration_name="Qwen_numia_iter${i}"
  dataset_spec="${DATASET_ROOT}/numia_prompt_dpo${i}"

  if [[ ! -d "$dataset_spec" ]]; then
    echo "[ERROR] Missing dataset directory $dataset_spec" >&2
    exit 1
  fi
  out_prefix="${base_path}/${iteration_prefix}${i}_${iteration_name}"

  if [[ $i -eq 1 ]]; then
    model_path="$initial_model"
  else
    prev=$((i-1))
    prev_dir="$RUN_DIR/Qwen_numia_iter${prev}"
    if [[ -d "${prev_dir}/final_checkpoint" ]]; then
      model_path="${prev_dir}/final_checkpoint"
    else
      model_path="${prev_dir}"
    fi
  fi

  run_iteration "$iteration_name" "$model_path" "$dataset_spec" "$out_prefix"
done

echo "[DONE] artifacts in $RUN_DIR"

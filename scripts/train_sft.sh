#!/usr/bin/env bash
# SFT training with future-view latent (world-model / WM) supervision + task-progress head.
# Run from the repository root: bash scripts/train_sft.sh
#
# Defaults assume 8 GPUs. For a single-GPU smoke test on the bundled sample data:
#   NPROC_PER_NODE=1 CUDA_VISIBLE_DEVICES=0 bash scripts/train_sft.sh
set -euo pipefail
set -x

# Repo root (this script lives in <root>/scripts).
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

# ====== overridable environment variables ======
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_PORT="${MASTER_PORT:-20231}"

# Base Qwen2.5-VL checkpoint: a local path or a Hugging Face hub id.
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
TRAIN_DATA_PATH="${TRAIN_DATA_PATH:-data/sample_train.json}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/sft}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-configs/zero2.json}"

# Per-module learning rates.
BACKBONE_LR="${BACKBONE_LR:-1e-4}"
WORLD_MODEL_LR="${WORLD_MODEL_LR:-1e-4}"

# Loss weights (applied inside the trainer).
LM_LOSS_WEIGHT="${LM_LOSS_WEIGHT:-1.0}"       # language modeling (action tokens)
WM_LOSS_WEIGHT="${WM_LOSS_WEIGHT:-0.01}"      # future-view latent (world-model) supervision
PROGRESS_LOSS_WEIGHT="${PROGRESS_LOSS_WEIGHT:-0.2}"  # task-progress head

# LoRA config (LoRA on the backbone; world-model/progress modules train full-rank).
LORA_ENABLE="${LORA_ENABLE:-True}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.0}"
LORA_BIAS="${LORA_BIAS:-none}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}"

AUTO_RESUME="${AUTO_RESUME:-True}"

torchrun \
  --nproc-per-node="${NPROC_PER_NODE}" \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr="localhost" \
  --master_port="${MASTER_PORT}" \
  train.py \
  --model_name_or_path "${MODEL_NAME_OR_PATH}" \
  --world_model_enable True \
  --progress_enable True \
  --lm_loss_weight "${LM_LOSS_WEIGHT}" \
  --wm_loss_weight "${WM_LOSS_WEIGHT}" \
  --progress_loss_weight "${PROGRESS_LOSS_WEIGHT}" \
  --train_data_path "${TRAIN_DATA_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --do_train True \
  --do_eval False \
  --num_train_epochs 2 \
  --per_device_train_batch_size 3 \
  --gradient_accumulation_steps 1 \
  --backbone_lr "${BACKBONE_LR}" \
  --world_model_lr "${WORLD_MODEL_LR}" \
  --learning_rate 1e-4 \
  --weight_decay 0.0 \
  --warmup_ratio 0.1 \
  --logging_steps 10 \
  --save_strategy "steps" \
  --save_steps 5000 \
  --save_total_limit 2 \
  --gradient_checkpointing True \
  --bf16 True \
  --deepspeed "${DEEPSPEED_CONFIG}" \
  --dataloader_num_workers 12 \
  --remove_unused_columns False \
  --lora_enable "${LORA_ENABLE}" \
  --lora_r "${LORA_R}" \
  --lora_alpha "${LORA_ALPHA}" \
  --lora_dropout "${LORA_DROPOUT}" \
  --lora_bias "${LORA_BIAS}" \
  --lora_target_modules "${LORA_TARGET_MODULES}" \
  --auto_resume "${AUTO_RESUME}"

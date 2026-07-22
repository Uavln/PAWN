#!/usr/bin/env bash
# Single-step inference on the sample data.
# Run from the repository root: bash scripts/infer.sh <ADAPTER_DIR>
set -euo pipefail
set -x

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

# Base Qwen2.5-VL checkpoint (local path or hub id).
BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
# SFT output: <OUTPUT_DIR>/checkpoint-XXXX/hf_model (LoRA adapter + world_model.bin).
ADAPTER_DIR="${1:-${ADAPTER_DIR:-checkpoints/sft/checkpoint-5000/hf_model}}"
# Attention backend: "sdpa" works out of the box; set ATTN_IMPL=flash_attention_2
# for speed if the flash-attn package is installed.
ATTN_IMPL="${ATTN_IMPL:-sdpa}"

python3 infer.py \
  --base_model_path "${BASE_MODEL_PATH}" \
  --adapter_dir "${ADAPTER_DIR}" \
  --input data/sample_infer.json \
  --output predictions.json \
  --num_rollouts 4 \
  --attn_implementation "${ATTN_IMPL}"

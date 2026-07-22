#!/usr/bin/env bash
# Closed-loop evaluation in the NavGym simulator.
# Run from the repository root: bash scripts/eval.sh <ADAPTER_DIR>
#
# Requires the AirNav benchmark data (NOT bundled). Expected layout:
#   data/airnav/maps/<map_name>.tif , data/airnav/maps/<map_name>.png   # ortho maps
#   data/airnav/objects.json , data/airnav/processed_descriptions.json
#   data/airnav/trajectories/airnav_<split>[_<difficulty>].json         # trajectories
# See README for details.
set -euo pipefail
set -x

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
ADAPTER_DIR="${1:-${ADAPTER_DIR:-checkpoints/sft/checkpoint-5000/hf_model}}"

# Point these at your AirNav benchmark files.
EVAL_DATA="${EVAL_DATA:-data/airnav/trajectories/instruction_val_seen.json}"
AIRNAV_DATA="${AIRNAV_DATA:-data/airnav/trajectories/airnav_val_seen.json}"
IMAGE_DIR="${IMAGE_DIR:-data/airnav/maps}"
# "sdpa" works out of the box; set ATTN_IMPL=flash_attention_2 for speed if installed.
ATTN_IMPL="${ATTN_IMPL:-sdpa}"

python3 eval.py \
  --base_model_path "${BASE_MODEL_PATH}" \
  --adapter_dir "${ADAPTER_DIR}" \
  --eval_data "${EVAL_DATA}" \
  --airnav_data "${AIRNAV_DATA}" \
  --image_dir "${IMAGE_DIR}" \
  --attn_implementation "${ATTN_IMPL}" \
  --num_rollouts 4 \
  --num_gpus -1 \
  --workers_per_gpu 1 \
  --output eval_results.json \
  --actions_output eval_actions.json

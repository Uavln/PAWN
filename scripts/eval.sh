#!/usr/bin/env bash
# Closed-loop evaluation in the NavGym simulator.
# Run from the repository root: bash scripts/eval.sh <ADAPTER_DIR>
#
# Requires the public CityNav benchmark data (NOT bundled). Expected layout:
#   data/rgbd-new/<map_name>.tif , data/rgbd-new/<map_name>.png   # ortho maps
#   data/cityrefer/objects.json , data/cityrefer/processed_descriptions.json
#   data/citynav/citynav_<split>[_<difficulty>].json             # mturk trajectories
# See README for details.
set -euo pipefail
set -x

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
ADAPTER_DIR="${1:-${ADAPTER_DIR:-checkpoints/sft/checkpoint-5000/hf_model}}"

# Point these at your CityNav benchmark files.
EVAL_DATA="${EVAL_DATA:-data/citynav/instruction_val_seen.json}"
CITYNAV_DATA="${CITYNAV_DATA:-data/citynav/citynav_val_seen.json}"
IMAGE_DIR="${IMAGE_DIR:-data/rgbd-new}"

python3 eval.py \
  --base_model_path "${BASE_MODEL_PATH}" \
  --adapter_dir "${ADAPTER_DIR}" \
  --eval_data "${EVAL_DATA}" \
  --citynav_data "${CITYNAV_DATA}" \
  --image_dir "${IMAGE_DIR}" \
  --num_rollouts 4 \
  --num_gpus -1 \
  --workers_per_gpu 1 \
  --output eval_results.json \
  --actions_output eval_actions.json

#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

# Configuration
MODEL_PATH="${MODEL_PATH:-<model_path>}"
SAMPLES_JSONL="<samples_jsonl>"
PROTECTION_ROOT="<protection_root>"
APPLICATION_NAME="<application_name>"
INPUT_FIELD="content"
TOPK_RATIO="0.02"

CHECKPOINT_DIRS=(
  "<checkpoint_before>"
  "<checkpoint_after>"
)
TASK_SPECS=(
  "<task_name>=<protection_folder>"
)

STATE_OUTPUT_DIR="<state_output_dir>"
LAYER_INDEX="20"
NUM_DIRECTIONS="4"
CURRENT_STATE_PATH="${STATE_OUTPUT_DIR}/gradient_surgery_state.pt"

require_config() {
  local name="$1"
  local value="$2"
  if [[ -z "${value}" || "${value}" == \<*\> ]]; then
    echo "Configure ${name} at the top of ${BASH_SOURCE[0]}." >&2
    exit 1
  fi
}

for config_name in \
  MODEL_PATH SAMPLES_JSONL PROTECTION_ROOT APPLICATION_NAME INPUT_FIELD \
  TOPK_RATIO STATE_OUTPUT_DIR LAYER_INDEX NUM_DIRECTIONS; do
  require_config "${config_name}" "${!config_name}"
done

for checkpoint_dir in "${CHECKPOINT_DIRS[@]}"; do
  require_config "CHECKPOINT_DIRS" "${checkpoint_dir}"
done

for task_spec in "${TASK_SPECS[@]}"; do
  require_config "TASK_SPECS" "${task_spec}"
done

if (( ${#CHECKPOINT_DIRS[@]} != ${#TASK_SPECS[@]} + 1 )); then
  echo "CHECKPOINT_DIRS must contain one more entry than TASK_SPECS." >&2
  exit 1
fi

TASK_ARGS=()
for task_spec in "${TASK_SPECS[@]}"; do
  TASK_ARGS+=(--task "${task_spec}")
done

echo "[1/2] Generating protection artifacts"
"${PYTHON_BIN}" "${SCRIPT_DIR}/protection.py" \
  --model "${MODEL_PATH}" \
  --data_path "${SAMPLES_JSONL}" \
  --output_dir "${PROTECTION_ROOT}" \
  --output_name "${APPLICATION_NAME}" \
  --input_field "${INPUT_FIELD}" \
  --topk_ratio "${TOPK_RATIO}"

echo "[2/2] Building historical dSVD directions"
"${PYTHON_BIN}" "${SCRIPT_DIR}/build_layer_hhist.py" \
  --project-root "${PROJECT_ROOT}" \
  --model-dirs "${CHECKPOINT_DIRS[@]}" \
  "${TASK_ARGS[@]}" \
  --protection-root "${PROTECTION_ROOT}" \
  --output-dir "${STATE_OUTPUT_DIR}" \
  --layer "${LAYER_INDEX}" \
  --num-directions "${NUM_DIRECTIONS}" \
  --write-gradient-surgery-state


# Hhist is recomputed from the complete checkpoint/task history, including prior applications.
echo "State ready: ${CURRENT_STATE_PATH}"

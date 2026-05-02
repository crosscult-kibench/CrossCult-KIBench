#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

BACKBONE="${BACKBONE:-qwen35}"
METHOD="${METHOD:-mcki}"
DATA_ROOT="${DATA_ROOT:-data/CrossCult-KIBench/cases}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/knowledge_insertion}"
GPU_ID="${GPU_ID:-0}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MAX_TOKENS="${MAX_TOKENS:-64}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
CONDA_ENV="${CONDA_ENV:-crosscult-kibench}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y-%m-%d_%H%M%S)}"

case "${BACKBONE}" in
  qwen35)
    BACKBONE_LABEL="Qwen35"
    BACKBONE_CONFIG_SUFFIX="qwen35"
    DEFAULT_MODEL_PATH="models/Qwen3.5-9B"
    ;;
  internvl35)
    BACKBONE_LABEL="InternVL_35"
    BACKBONE_CONFIG_SUFFIX="internvl35"
    DEFAULT_MODEL_PATH="models/InternVL3_5-8B-HF"
    ;;
  *)
    echo "Unsupported BACKBONE: ${BACKBONE}" >&2
    exit 2
    ;;
esac

MODEL_PATH="${MODEL_PATH:-${DEFAULT_MODEL_PATH}}"
DEVICE="${DEVICE:-cuda:${GPU_ID}}"

case "${METHOD}" in
  pre_insert)
    CONFIG_PATH="configs/knowledge_insertion/PreInsert/PreInsert_${BACKBONE_CONFIG_SUFFIX}.json"
    ;;
  finetune)
    CONFIG_PATH="configs/knowledge_insertion/Finetune/Finetune_${BACKBONE_CONFIG_SUFFIX}.json"
    ;;
  ike)
    CONFIG_PATH="configs/knowledge_insertion/IKE/IKE_${BACKBONE_CONFIG_SUFFIX}.json"
    ;;
  mend)
    CONFIG_PATH="configs/knowledge_insertion/MEND/MEND_${BACKBONE_CONFIG_SUFFIX}.json"
    ;;
  serac)
    CONFIG_PATH="configs/knowledge_insertion/SERAC/SERAC_${BACKBONE_CONFIG_SUFFIX}.json"
    ;;
  mscke)
    CONFIG_PATH="configs/knowledge_insertion/MSCKE/MSCKE_${BACKBONE_CONFIG_SUFFIX}.json"
    ;;
  mcki)
    CONFIG_PATH="configs/knowledge_insertion/MCKI/MCKI_${BACKBONE_CONFIG_SUFFIX}.json"
    ;;
  *)
    echo "Unsupported METHOD: ${METHOD}" >&2
    exit 2
    ;;
esac

RUN_DIR="${OUTPUT_ROOT}/${BACKBONE_LABEL}/${RUN_STAMP}_${METHOD}_${BACKBONE}"
INSERTER_DIR="${RUN_DIR}/inserter"
RESULTS_FILE="${RUN_DIR}/results.json"
TRAIN_LOG="${RUN_DIR}/train.log"
EVAL_LOG="${RUN_DIR}/eval.log"

mkdir -p "${RUN_DIR}"

CONDA_BASE="$(conda info --base)"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

CONFIG_JSON="$(tr -d '\n' < "${CONFIG_PATH}")"

train_args=(
  --method "${METHOD}"
  --model_path "${MODEL_PATH}"
  --train_single_json "${DATA_ROOT}/train.json"
  --output_dir "${INSERTER_DIR}"
  --device "${DEVICE}"
  --batch_size "${BATCH_SIZE}"
  --max_tokens "${MAX_TOKENS}"
  --config_json "${CONFIG_JSON}"
  --log_file "${TRAIN_LOG}"
)

if [[ -n "${MAX_TRAIN_BATCHES:-}" ]]; then
  train_args+=(--max_train_batches "${MAX_TRAIN_BATCHES}")
fi

eval_args=(
  --method "${METHOD}"
  --inserter_dir "${INSERTER_DIR}"
  --single_json "${DATA_ROOT}/test_single.json"
  --sequential_json "${DATA_ROOT}/test_sequential.json"
  --output_file "${RESULTS_FILE}"
  --device "${DEVICE}"
  --batch_size "${BATCH_SIZE}"
  --max_new_tokens "${MAX_NEW_TOKENS}"
  --log_file "${EVAL_LOG}"
)

if [[ -n "${MAX_EVAL_BATCHES:-}" ]]; then
  eval_args+=(--max_eval_batches "${MAX_EVAL_BATCHES}")
fi

echo "[main-experiment] backbone=${BACKBONE} method=${METHOD} device=${DEVICE}"
echo "[main-experiment] model=${MODEL_PATH}"
echo "[main-experiment] config=${CONFIG_PATH}"
echo "[main-experiment] output=${RUN_DIR}"

python -m knowledge_insertion.cli.train "${train_args[@]}"
python -m knowledge_insertion.cli.evaluate "${eval_args[@]}"

echo "[main-experiment] finished: ${RESULTS_FILE}"

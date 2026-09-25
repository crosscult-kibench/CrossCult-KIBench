#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[env] using conda environment: crosscult-kibench"
set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate crosscult-kibench
set -u

python -m knowledge_insertion.cli.llm_evaluate "$@"

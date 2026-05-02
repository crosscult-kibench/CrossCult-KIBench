#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
METHODS=(pre_insert finetune ike mend serac mscke mcki)

for method in "${METHODS[@]}"; do
  BACKBONE=internvl35 METHOD="${method}" bash "${ROOT_DIR}/scripts/run_main_experiment.sh"
done

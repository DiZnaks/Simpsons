#!/usr/bin/env bash
set -e

mkdir -p runs models reports/figures logs

if [[ -z "${DATA_DIR:-}" ]]; then
    DATA_DIR=$(python -c "import kagglehub; print(kagglehub.competition_download('mipt-dafe-ml-2026-simpsons'))")
fi
export DATA_DIR

ARGS=()
[[ -n "${MODELS:-}" ]] && ARGS+=(--models "$MODELS")
[[ -n "${STAGES:-}" ]] && ARGS+=(--stages "$STAGES")
[[ "${RETRAIN:-0}" == "1" ]] && ARGS+=(--force)
[[ "${RESUME:-0}" == "1" ]] && ARGS+=(--resume)

python -m src.run list
python -m src.run train --data "$DATA_DIR" "${ARGS[@]}"
python -m src.run compare ${MODELS:+--models "$MODELS"} || true

if [[ -n "${SUBMIT:-}" ]]; then
    python -m src.run evaluate --model "$SUBMIT" --data "$DATA_DIR"
    python -m src.run predict --model "$SUBMIT" --data "$DATA_DIR" --output "submission_${SUBMIT}.csv"
fi

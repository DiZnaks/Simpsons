#!/usr/bin/env bash
# Только стекинг на уже обученных моделях (веса в models/). Состав: configs/stack.yaml.
#   bash run_stack.sh
#   STACK_MEMBERS=final_dropout,final_nodropout,cifar_ft,cnn_cw bash run_stack.sh   # другой состав
#   EXCLUDE=final_nodropout bash run_stack.sh                                    # убрать участника (останется < 2 — ошибка)
#   TRAIN_EXTRA=1 bash run_stack.sh      # сначала обучить запасных (cnn_cw, cnn72_cw — веса классов для macro-F1)
set -e
python -m pip install -q -r requirements.txt kaggle kagglehub
if [[ -z "${DATA_DIR:-}" ]]; then
    DATA_DIR=$(python -c "import kagglehub; print(kagglehub.competition_download('mipt-dafe-ml-2026-simpsons'))")
fi
export DATA_DIR; echo "$DATA_DIR"

if [[ "${TRAIN_EXTRA:-0}" == "1" ]]; then
    python -m src.run train --data "$DATA_DIR" --models cnn_cw,cnn72_cw
    [[ -z "${STACK_MEMBERS:-}" ]] && STACK_MEMBERS="final_dropout,final_nodropout,cifar_ft,cnn_cw,cnn72_cw"
fi

EXTRA=()
[[ -n "${STACK_MEMBERS:-}" ]] && EXTRA+=(--members "$STACK_MEMBERS")
[[ -n "${EXCLUDE:-}" ]] && EXTRA+=(--exclude "$EXCLUDE")
python -m src.stack list
python -m src.stack fit     --stack-config configs/stack.yaml --data "$DATA_DIR" "${EXTRA[@]}"
python -m src.stack predict --stack-config configs/stack.yaml --data "$DATA_DIR" --output submission_stack.csv

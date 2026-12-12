#!/usr/bin/env bash
set -e

if [[ -z "${DATA_DIR:-}" ]]; then
    DATA_DIR=$(python -c "import kagglehub; print(kagglehub.competition_download('mipt-dafe-ml-2026-simpsons'))")
fi
export DATA_DIR

run_exp() {
    local members="$1"
    local tag="$2"
    echo "=== Стекинг: $tag ($members) ==="
    python -m src.stack fit --stack-config configs/stack.yaml --data "$DATA_DIR" \
        --members "$members" --tag "$tag"
    python -m src.stack predict --stack-config configs/stack.yaml --data "$DATA_DIR" \
        --tag "$tag" --output "submission_${tag}.csv"
}

if [[ -n "${MEMBERS:-}" ]]; then
    run_exp "$MEMBERS" "${TAG:-custom_stack}"
else
    run_exp "cifar_ft,final_dropout,final_nodropout" "exp1_all3"
    run_exp "cifar_ft,final_dropout" "exp2_cifar_dropout"
    run_exp "cifar_ft,final_nodropout" "exp3_cifar_nodropout"
fi

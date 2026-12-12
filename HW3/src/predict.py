"""Инференс и CSV для Kaggle.
python -m src.predict --config configs/cifar_ft.yaml --data <данные> --weights models/cifar_ft.pt --output submission.csv"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .data import find_sample_submission, load_test_images
from .members import build_predictor
from .utils import choose_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--sample", default=None, help="по умолчанию sample_submission.csv из каталога данных")
    args = parser.parse_args()

    predictor, cfg = build_predictor(args.config, args.weights, choose_device())
    sample_path = Path(args.sample) if args.sample else find_sample_submission(args.data)
    with sample_path.open(encoding="utf-8-sig", newline="") as f:
        ids = [row["Id"] for row in csv.DictReader(f)]          # порядок и Id — как в образце

    predicted = predictor.proba(load_test_images(predictor.size, args.data, ids)).argmax(1)
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Id", "Expected"])
        writer.writerows(zip(ids, (predictor.classes[i] for i in predicted)))
    print(f"Сохранено {len(ids)} предсказаний в {args.output}")


if __name__ == "__main__":
    main()

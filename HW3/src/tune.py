"""Подбор гиперпараметров по сетке на одной и той же валидации.
python -m src.tune --config configs/final_dropout.yaml --data <данные> --out-config configs/best_tuned.yaml --out-weights models/best_tuned.pt
(вспомогательный инструмент: перебирает PARAM_GRID для CNN-конфига; в основной конвейер run.sh не входит)"""
from __future__ import annotations

import argparse
import csv
import itertools
from copy import deepcopy
from pathlib import Path

import yaml

from .data import prepare_train_val
from .train import fit, save_checkpoint, save_history
from .utils import choose_device, load_config

# Перебираемые параметры (ключ — путь в конфиге через точку). Данные и разбиение не менять:
# данные читаются один раз для всех запусков.
PARAM_GRID = {
    "train.lr": [0.001, 0.003],
    "model.dropout": [0.1, 0.2],
}
FORBIDDEN = {"data.size", "data.val_fraction", "data.stack_fraction", "seed"}


def set_nested(cfg: dict, key_path: str, value) -> None:
    keys = key_path.split(".")
    node = cfg
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out-weights", default="models/best_tuned.pt")
    parser.add_argument("--out-config", default="configs/best_tuned.yaml")
    parser.add_argument("--runs", default="runs")
    args = parser.parse_args()

    if FORBIDDEN & set(PARAM_GRID):
        raise ValueError(f"Эти параметры нельзя перебирать: {sorted(FORBIDDEN & set(PARAM_GRID))}")
    base = load_config(args.config)
    device = choose_device()
    prepared = prepare_train_val(base, args.data)
    classes = prepared["classes"]

    keys = list(PARAM_GRID)
    combinations = list(itertools.product(*PARAM_GRID.values()))
    print(f"Устройство: {device} | Всего запусков: {len(combinations)}")

    rows, best = [], None
    for run_id, values in enumerate(combinations, 1):
        cfg = deepcopy(base)
        params = dict(zip(keys, values))
        for key, value in params.items():
            set_nested(cfg, key, value)
        cfg["name"] = f"tune_{run_id:02d}"
        print(f"\n--- Запуск {run_id}/{len(combinations)}: {params} ---")
        result = fit(cfg, prepared, device)
        save_history(Path(args.runs), cfg, result)
        rows.append({"run": cfg["name"], "val_micro_f1": round(result["best_micro_f1"], 4),
                     "val_macro_f1": round(result["best_macro_f1"], 4),
                     "best_epoch": result["best_epoch"], "minutes": round(result["seconds"] / 60, 2), **params})
        if best is None or result["best_micro_f1"] > best[0]:
            best = (result["best_micro_f1"], cfg, result)

    _, best_cfg, best_result = best
    best_cfg["name"] = "best_tuned"
    save_checkpoint(Path(args.out_weights), best_result, best_cfg, classes)
    out_config = Path(args.out_config)
    out_config.parent.mkdir(parents=True, exist_ok=True)
    out_config.write_text(yaml.safe_dump(best_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    rows.sort(key=lambda r: r["val_micro_f1"], reverse=True)
    Path("reports").mkdir(exist_ok=True)
    with open("reports/tuning_results.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("\n=== ИТОГИ ===")
    for row in rows:
        print(row)
    print(f"Лучший конфиг: {out_config} | веса: {args.out_weights}")


if __name__ == "__main__":
    main()

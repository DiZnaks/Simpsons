"""Сводная таблица и графики по всем запускам из runs/.
python -m src.compare --runs runs --out reports"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--out", default="reports")
    parser.add_argument("--only", nargs="*", default=None, help="имена запусков (папки в runs/), остальные игнорируются")
    args = parser.parse_args()

    paths = sorted(Path(args.runs).glob("*/history.json"))
    if args.only:
        paths = [p for p in paths if p.parent.name in set(args.only)]
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    lines = ["| Запуск | Параметры | Лучшая эпоха | micro-F1 (val) | macro-F1 (val) | Обучение, с |",
             "|:--|--:|--:|--:|--:|--:|"]
    for run in runs:
        lines.append(f"| {run['name']} | {run['parameters']:,} | {run['best_epoch']} | "
                     f"{run['best_micro_f1']:.4f} | {run['best_macro_f1']:.4f} | {run['train_seconds']:.0f} |")
    (out / "experiments_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for run in runs:
        nan = float("nan")
        epochs = [h["epoch"] for h in run["history"]]
        for h in run["history"]:
            for key in ("train_loss", "val_loss", "micro_f1"):
                h[key] = nan if h.get(key) is None else h[key]
        axes[0].plot(epochs, [h["train_loss"] for h in run["history"]], label=run["name"])
        axes[1].plot(epochs, [h["val_loss"] for h in run["history"]], label=run["name"])
        axes[2].plot(epochs, [h["micro_f1"] for h in run["history"]], label=run["name"])
    for axis, title in zip(axes, ["Train loss", "Validation loss", "Validation micro-F1"]):
        axis.set(xlabel="эпоха", title=title)
        axis.grid(alpha=.3)
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "figures" / "compare_runs.png", dpi=150)


if __name__ == "__main__":
    main()

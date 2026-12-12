"""Оценка сохранённых весов на val и, если есть, на stack-части.
python -m src.evaluate --config configs/cifar_ft.yaml --data <данные> --weights models/cifar_ft.pt"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import prepare_train_val
from .members import build_predictor
from .utils import choose_device, confusion_matrix, f1_scores, load_config


def plot_confusion(cm: np.ndarray, classes: list[str], path: Path, title: str) -> None:
    normalized = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(12, 11))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=6)
    ax.set_yticks(range(len(classes)), classes, fontsize=6)
    ax.set(xlabel="Предсказанный класс", ylabel="Истинный класс", title=title)
    fig.colorbar(image, ax=ax, shrink=.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_errors(images: torch.Tensor, labels: np.ndarray, probs: np.ndarray,
                classes: list[str], path: Path, limit: int = 24) -> None:
    predicted = probs.argmax(1)
    wrong = np.flatnonzero(predicted != labels)
    if len(wrong) == 0:
        return
    wrong = wrong[np.argsort(-probs.max(1)[wrong])][:limit]      # самые уверенные ошибки
    cols = 6
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.4 * cols, 2.7 * rows), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, index in zip(axes.ravel(), wrong):
        axis.imshow(images[index].permute(1, 2, 0).numpy())
        axis.set_title(f"{classes[labels[index]]}\n→ {classes[predicted[index]]} "
                       f"({probs[index, predicted[index]]:.2f})", fontsize=7)
    fig.suptitle("Примеры ошибок: истинный → предсказанный (уверенность)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--figures", default="reports/figures")
    args = parser.parse_args()

    predictor, cfg = build_predictor(args.config, args.weights, choose_device())
    classes = predictor.classes
    prepared = prepare_train_val(cfg, args.data)
    assert prepared["classes"] == classes, "Список классов не совпадает с сохранённым"

    splits = {"val": prepared["val_idx"]}
    if len(prepared["stack_idx"]):
        splits["stack"] = prepared["stack_idx"]
    figures = Path(args.figures)
    figures.mkdir(parents=True, exist_ok=True)
    name, metrics = cfg["name"], {}
    for split, idx in splits.items():
        images, labels = prepared["images"][torch.from_numpy(idx)], prepared["labels"][idx]
        probs = predictor.proba(images)
        cm = confusion_matrix(labels, probs.argmax(1), len(classes))
        metrics[split] = f1_scores(cm)
        print(f"{split} ({len(labels)} изображений): micro-F1 {metrics[split]['micro_f1']:.4f}, "
              f"macro-F1 {metrics[split]['macro_f1']:.4f}")
        suffix = "" if split == "val" else f"_{split}"
        plot_confusion(cm, classes, figures / f"confusion_{name}{suffix}.png",
                       f"Матрица ошибок (доля по строке), {split}")
        plot_errors(images, labels, probs, classes, figures / f"errors_{name}{suffix}.png")
    (figures / f"metrics_{name}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

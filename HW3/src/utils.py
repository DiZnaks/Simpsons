"""Общие вспомогательные функции: конфиги, seed, метрики, предсказания."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """cm[i, j] — сколько объектов класса i предсказано как j."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def f1_scores(cm: np.ndarray) -> dict[str, float]:
    """micro-F1 (метрика соревнования) и macro-F1 по матрице ошибок."""
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    micro = 2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1)
    denom = 2 * tp + fp + fn
    per_class = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return {"micro_f1": float(micro), "macro_f1": float(per_class.mean())}


def per_class_f1(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(float)
    denom = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def balanced_accuracy(cm: np.ndarray) -> float:
    """Средняя полнота по классам, которые есть в выборке."""
    support = cm.sum(1)
    recall = np.divide(np.diag(cm), support, out=np.zeros(len(cm)), where=support > 0)
    return float(recall[support > 0].mean())


@torch.no_grad()
def collect_logits(model: torch.nn.Module, loader, device: torch.device, tta: bool = False):
    """Логиты (N, C) и метки (N,) по всему загрузчику. Модель переводится в eval()."""
    model.eval()
    logits, labels = [], []
    for images, targets in loader:
        images = images.to(device)
        out = model(images)
        if tta:  # усреднение вероятностей с горизонтальным отражением
            mean_prob = (out.softmax(-1) + model(images.flip(-1)).softmax(-1)) / 2
            out = mean_prob.clamp_min(1e-12).log()
        logits.append(out.float().cpu())
        labels.append(targets)
    return torch.cat(logits), torch.cat(labels)

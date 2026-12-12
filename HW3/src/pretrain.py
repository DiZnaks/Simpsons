"""Предобучение CNN на CIFAR-10 (датасет семинара 11) перед дообучением на Симпсонах.

Та же архитектура свёрточной части (widths, BatchNorm), что у моделей для Симпсонов; голова на 10 классов.
Картинки 32x32 увеличиваются до data.size (по умолчанию 64 — как вход Симпсонов), аугментации как в семинаре 11:
RandomCrop с reflect-паддингом, отражение, ColorJitter. Нормализация теми же константами, что у Симпсонов.
CIFAR-10 скачивается через torchvision в data.root (нужен интернет при первом запуске; можно положить
каталог cifar-10-batches-py в data.root заранее).

python -m src.pretrain --config configs/pretrain_cifar10.yaml [--resume]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .train import run_training
from .utils import choose_device, load_config


def resize_uint8(images: torch.Tensor, size: int, batch: int = 2000) -> torch.Tensor:
    out = []
    for start in range(0, len(images), batch):
        chunk = F.interpolate(images[start:start + batch].float(), size=(size, size), mode="bilinear",
                              align_corners=False)
        out.append(chunk.round().clamp(0, 255).to(torch.uint8))
    return torch.cat(out)


def select_cifar(labels: np.ndarray, train_size: int, val_size: int, seed: int):
    """Поровну из каждого из 10 классов официального train CIFAR-10: val_size для валидации, train_size для обучения."""
    per_val, per_train = val_size // 10, train_size // 10
    if per_val + per_train > 5000:
        raise ValueError("train_size + val_size не должно превышать 50000")
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for cls in range(10):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        val_idx.extend(idx[:per_val])
        train_idx.extend(idx[per_val:per_val + per_train])
    return np.sort(np.asarray(train_idx)), np.sort(np.asarray(val_idx))


def load_cifar10_prepared(cfg: dict) -> dict:
    """Данные в том же формате, что prepare_train_val для Симпсонов, чтобы использовать общий train.fit."""
    from torchvision.datasets import CIFAR10
    data_cfg = cfg["data"]
    try:
        dataset = CIFAR10(root=data_cfg.get("root", "data_cifar"), train=True, download=True)
    except Exception as error:
        raise RuntimeError(f"Не удалось получить CIFAR-10 ({error}). Проверьте интернет или положите "
                           f"cifar-10-batches-py в {data_cfg.get('root', 'data_cifar')}") from error
    labels = np.asarray(dataset.targets, dtype=np.int64)
    train_idx, val_idx = select_cifar(labels, data_cfg["train_size"], data_cfg["val_size"], cfg["seed"])
    chosen = np.concatenate([train_idx, val_idx])
    images = torch.from_numpy(dataset.data[chosen]).permute(0, 3, 1, 2).contiguous()   # uint8 (N, 3, 32, 32)
    if data_cfg["size"] != 32:
        images = resize_uint8(images, data_cfg["size"])
    return {"classes": list(dataset.classes), "images": images, "labels": labels[chosen],
            "train_idx": np.arange(len(train_idx)), "val_idx": np.arange(len(train_idx), len(chosen)),
            "stack_idx": np.zeros(0, dtype=np.int64), "paths": []}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pretrain_cifar10.yaml")
    parser.add_argument("--weights", default=None, help="по умолчанию output.weights из конфига")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--figures", default="reports/figures")
    parser.add_argument("--resume", action="store_true", help="продолжить обучение с уже имеющихся весов")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = choose_device()
    prepared = load_cifar10_prepared(cfg)
    print(f"CIFAR-10 | {device} | train: {len(prepared['train_idx'])}, val: {len(prepared['val_idx'])}, "
          f"размер {cfg['data']['size']} px")
    weights = Path(args.weights or cfg.get("output", {}).get("weights") or f"models/{cfg['name']}.pt")
    result = run_training(cfg, prepared, weights, Path(args.runs), Path(args.figures), resume=args.resume, device=device)
    print(f"Предобучение завершено: val accuracy на CIFAR-10 {result['best_micro_f1']:.4f} (эпоха {result['best_epoch']})")


if __name__ == "__main__":
    main()

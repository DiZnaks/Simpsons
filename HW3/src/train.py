"""Обучение на Симпсонах: python -m src.train --config configs/cifar_ft.yaml --data <каталог данных> [--resume]
(для обучения по расписанию стадий и выборочного обучения используйте python -m src.run train)

Повторное обучение: запуск при уже существующих весах обучает модель заново; прежние веса и лог не теряются,
а переносятся в models/archive/ и runs/<имя>/archive/. С флагом --resume обучение продолжается с имеющихся весов."""
from __future__ import annotations

import argparse
import shutil
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from .data import make_loaders, prepare_train_val
from .model import build_model, count_parameters, load_backbone
from .runlog import RunLogger, collect_run_info
from .utils import (balanced_accuracy, choose_device, collect_logits, confusion_matrix, f1_scores, load_config,
                    per_class_f1, seed_everything)


def make_optimizer(parameters, train_cfg: dict) -> torch.optim.Optimizer:
    name, lr, decay = train_cfg["optimizer"].lower(), train_cfg["lr"], train_cfg.get("weight_decay", 0.0)
    if name == "adam":
        return torch.optim.Adam(parameters, lr=lr, weight_decay=decay)
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=decay)
    if name in ("sgd", "nesterov"):
        return torch.optim.SGD(parameters, lr=lr, momentum=0.9, nesterov=True, weight_decay=decay)
    raise ValueError(f"Неизвестный оптимизатор: {name}")


def make_class_weights(labels: np.ndarray, n_classes: int, mode: str | None):
    """Веса классов для CrossEntropyLoss: редкие классы получают больший вес (поднимает macro-F1)."""
    if mode in (None, "none"):
        return None
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64).clip(min=1)
    if mode == "sqrt":                      # w ~ 1/sqrt(n_c): умеренная компенсация дисбаланса
        weights = 1.0 / np.sqrt(counts)
    elif mode == "effective":               # эффективное число образцов (Cui et al., 2019), beta=0.999
        weights = (1.0 - 0.999) / (1.0 - 0.999 ** counts)
    else:
        raise ValueError(f"Неизвестный class_weight: {mode}")
    weights = weights / (weights * counts).sum() * counts.sum()
    return torch.tensor(weights, dtype=torch.float32)


def make_scheduler(optimizer, train_cfg: dict, steps_per_epoch: int):
    kind = train_cfg.get("scheduler", "none")
    total = train_cfg["epochs"] * steps_per_epoch
    if kind == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[g["lr"] for g in optimizer.param_groups],
                                                   total_steps=total)
    if kind == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total)
    return None


def fit(cfg: dict, prepared: dict, device: torch.device, verbose: bool = True, logger: RunLogger | None = None,
        resume_state: dict | None = None, epoch_offset: int = 0) -> dict:
    """Одно обучение на готовых данных. Возвращает лучшие веса, историю и время.

    resume_state — state_dict, с которого продолжаем (тогда предобучение init_from и заморозка не применяются);
    epoch_offset — сколько эпох модель уже прошла (для сквозной нумерации в логе)."""
    seed_everything(cfg["seed"])
    classes = prepared["classes"]
    train_loader, val_loader = make_loaders(cfg, prepared)
    train_cfg = cfg["train"]
    model = build_model(cfg["model"], len(classes))
    init_from = None if resume_state is not None else cfg["model"].get("init_from")   # предобучение на другом датасете
    if resume_state is not None:
        model.load_state_dict(resume_state)
    elif init_from:
        load_backbone(model, init_from)                  # переносится только свёрточная часть; голова новая
    model = model.to(device)
    finetune = (train_cfg.get("finetune") or {}) if init_from else {}
    backbone = [p for n, p in model.named_parameters() if n.startswith("features.")]
    head = [p for n, p in model.named_parameters() if not n.startswith("features.")]
    if finetune:                                         # у предобученной части скорость обучения ниже
        groups = [{"params": head, "lr": train_cfg["lr"]},
                  {"params": backbone, "lr": train_cfg["lr"] * finetune.get("backbone_lr_mult", 1.0)}]
    else:
        groups = model.parameters()
    freeze_epochs = finetune.get("freeze_epochs", 0)     # первые эпохи учится только голова
    optimizer = make_optimizer(groups, train_cfg)
    run_info = collect_run_info(cfg, prepared, device, model, optimizer, {
        "init_from": init_from, "resumed": resume_state is not None, "epoch_offset": epoch_offset,
        "finetune": finetune or None, "steps_per_epoch": len(train_loader)})
    scheduler = make_scheduler(optimizer, train_cfg, len(train_loader))
    class_weights = make_class_weights(prepared["labels"][prepared["train_idx"]], len(classes),
                                       train_cfg.get("class_weight", "none"))
    criterion = nn.CrossEntropyLoss(weight=None if class_weights is None else class_weights.to(device),
                                    label_smoothing=train_cfg.get("label_smoothing", 0.0))
    select_by = train_cfg.get("select_by", "micro_f1")   # по какой метрике выбирать лучшую эпоху
    plain_ce = nn.CrossEntropyLoss()
    if logger is not None:
        logger.start(run_info)

    history, best, best_state = [], None, None
    started = time.perf_counter()
    for epoch in range(1, train_cfg["epochs"] + 1):
        epoch_start = time.perf_counter()
        frozen = bool(freeze_epochs) and epoch <= freeze_epochs
        if freeze_epochs:
            for parameter in backbone:
                parameter.requires_grad_(not frozen)
        model.train()
        total, count, correct, steps = 0.0, 0, 0, 0
        grad_sum = torch.zeros((), device=device)
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            grad_sum += torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))   # только измеряем норму
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            total += loss.item() * len(labels)
            correct += (outputs.argmax(1) == labels).sum().item()
            count += len(labels)
            steps += 1

        logits, labels = collect_logits(model, val_loader, device)
        cm = confusion_matrix(labels.numpy(), logits.argmax(-1).numpy(), len(classes))
        scores = f1_scores(cm)
        lrs = [g["lr"] for g in optimizer.param_groups]
        record = {"epoch": epoch_offset + epoch, "epoch_in_run": epoch,
                  "train_loss": total / count, "train_accuracy": correct / count,
                  "val_loss": plain_ce(logits, labels).item(), "val_accuracy": scores["micro_f1"], **scores,
                  "balanced_accuracy": balanced_accuracy(cm), "lr": lrs[0], "lr_groups": lrs,
                  "backbone_frozen": frozen, "grad_norm_mean": float(grad_sum) / max(steps, 1),
                  "epoch_seconds": time.perf_counter() - epoch_start,
                  "elapsed_seconds": time.perf_counter() - started,
                  "val_per_class_f1": {c: round(float(f), 4) for c, f in zip(classes, per_class_f1(cm))}}
        history.append(record)
        key = (record[select_by], -record["val_loss"])
        if best is None or key > best[0]:
            best = (key, len(history) - 1)
            best_state = deepcopy(model.state_dict())   # независимая копия лучших весов
        record["best_so_far"] = best[1] == len(history) - 1
        if verbose:
            print(f"{record['epoch']:3d}  train {record['train_loss']:.3f}  val {record['val_loss']:.3f}  "
                  f"micro-F1 {record['micro_f1']:.4f}  macro-F1 {record['macro_f1']:.4f}"
                  f"{'  *' if record['best_so_far'] else ''}{'  [backbone заморожен]' if frozen else ''}")
        if logger is not None:
            logger.epoch(record)

    best_record = history[best[1]]
    return {"state": best_state, "history": history, "best_epoch": best_record["epoch"],
            "best_micro_f1": best_record["micro_f1"], "best_macro_f1": best_record["macro_f1"],
            "select_by": select_by, "best_score": best_record[select_by],
            "seconds": time.perf_counter() - started, "parameters": count_parameters(model),
            "device": str(device), "run_info": run_info, "epochs_done": epoch_offset + train_cfg["epochs"]}


def save_checkpoint(path: Path, result: dict, cfg: dict, classes: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": result["state"], "classes": classes, "config": cfg, "best_epoch": result["best_epoch"],
                "best_score": result["best_score"], "select_by": result["select_by"],
                "epochs_done": result["epochs_done"]}, path)


def save_history(runs_dir: Path, cfg: dict, result: dict) -> None:
    """Итоговый JSON-лог одним файлом (для запусков без RunLogger, например из tune.py)."""
    logger = RunLogger(Path(runs_dir) / cfg["name"] / "history.json", cfg)
    logger.doc["run_info"] = result.get("run_info")
    logger.finish(result)


def archive_file(path: Path, archive_dir: Path) -> Path | None:
    """Переносит файл в archive_dir с отметкой времени, чтобы повторное обучение ничего не стирало."""
    if not path.is_file():
        return None
    archive_dir.mkdir(parents=True, exist_ok=True)
    destination = archive_dir / f"{path.stem}_{datetime.now().strftime('%Y%m%d-%H%M%S')}{path.suffix}"
    shutil.move(str(path), str(destination))
    return destination


def plot_curves(history: list[dict], path: Path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="val")
    axes[0].set(title="Loss", xlabel="эпоха")
    axes[1].plot(epochs, [h["micro_f1"] for h in history], label="val micro-F1")
    axes[1].plot(epochs, [h["macro_f1"] for h in history], label="val macro-F1")
    axes[1].set(title="Метрики на валидации", xlabel="эпоха")
    for axis in axes:
        axis.grid(alpha=.3)
        axis.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_training(cfg: dict, prepared: dict, weights_path: Path, runs_dir: Path, figures_dir: Path,
                 resume: bool = False, device: torch.device | None = None) -> dict:
    """Полный цикл одной модели: обучение, JSON-лог по эпохам, сохранение весов, графики.

    Повторное обучение (веса уже есть): прежние веса и лог уходят в архив, обучение идёт заново.
    resume=True: старт с имеющихся весов, новый цикл из train.epochs эпох со скоростью обучения lr * resume_lr_mult
    (по умолчанию 0.3); веса перезаписываются, только если новый результат лучше прежнего."""
    device, cfg = device or choose_device(), deepcopy(cfg)
    runs_dir, figures_dir, weights_path = Path(runs_dir), Path(figures_dir), Path(weights_path)
    resume_state, offset, previous = None, 0, None
    if resume:
        if not weights_path.is_file():
            raise FileNotFoundError(f"Нет весов для продолжения: {weights_path}. Обучите модель без --resume")
        previous = torch.load(weights_path, map_location="cpu")
        resume_state, offset = previous["state_dict"], previous.get("epochs_done", previous.get("best_epoch", 0))
        cfg["train"]["lr"] *= cfg["train"].get("resume_lr_mult", 0.3)
        print(f"Продолжаем с {weights_path} (пройдено эпох: {offset}), lr x{cfg['train'].get('resume_lr_mult', 0.3)}")
    elif weights_path.is_file():
        print(f"Веса {weights_path} уже есть: модель будет обучена заново, прежние сохранятся в архиве")

    log_path = runs_dir / cfg["name"] / "history.json"
    old_log = archive_file(log_path, runs_dir / cfg["name"] / "archive")
    if old_log:
        print(f"Прежний лог перенесён: {old_log}")
    logger = RunLogger(log_path, cfg)
    result = fit(cfg, prepared, device, logger=logger, resume_state=resume_state, epoch_offset=offset)

    better = (previous is None or previous.get("best_score") is None
              or previous.get("select_by") != result["select_by"] or result["best_score"] >= previous["best_score"])
    result["weights_updated"] = better
    if better:
        old_weights = archive_file(weights_path, weights_path.parent / "archive")
        if old_weights:
            print(f"Прежние веса перенесены: {old_weights}")
        save_checkpoint(weights_path, result, cfg, prepared["classes"])
    else:
        print(f"Продолжение не улучшило {result['select_by']} ({result['best_score']:.4f} < {previous['best_score']:.4f}): "
              f"прежние веса оставлены без изменений")
    logger.finish(result)
    plot_curves(result["history"], figures_dir / f"curves_{cfg['name']}.png", cfg["name"])
    print(f"Лучшая эпоха {result['best_epoch']}: val micro-F1 {result['best_micro_f1']:.4f}, macro-F1 "
          f"{result['best_macro_f1']:.4f}, время {result['seconds'] / 60:.1f} мин | лог: {log_path}"
          + (f" | веса: {weights_path}" if better else ""))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--weights", default=None, help="по умолчанию output.weights из конфига или models/<name>.pt")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--figures", default="reports/figures")
    parser.add_argument("--resume", action="store_true", help="продолжить обучение с уже имеющихся весов")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = choose_device()
    print("PyTorch", torch.__version__, "|", device)
    prepared = prepare_train_val(cfg, args.data)
    print(f"классов: {len(prepared['classes'])}, train: {len(prepared['train_idx'])}, "
          f"val: {len(prepared['val_idx'])}, stack: {len(prepared['stack_idx'])}")
    weights = Path(args.weights or cfg.get("output", {}).get("weights") or f"models/{cfg['name']}.pt")
    run_training(cfg, prepared, weights, Path(args.runs), Path(args.figures), resume=args.resume, device=device)


if __name__ == "__main__":
    main()

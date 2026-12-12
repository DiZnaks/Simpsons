"""JSON-логи обучения: параметры запуска и характеристики каждой эпохи.

Файл runs/<имя модели>/history.json пишется после КАЖДОЙ эпохи (атомарно), поэтому при прерывании обучения лог
остаётся. Структура:
  name, status (running | finished), started_at, finished_at,
  config            — полный конфиг запуска,
  run_info          — параметры запуска: версии, устройство, размеры train/val/stack, число параметров,
                      оптимизатор и скорости обучения по группам, шаги на эпоху, коммит git, продолжение/предобучение,
  best_epoch, best_micro_f1, best_macro_f1, select_by, best_score, parameters, train_seconds, epochs_done, weights_updated,
  history           — список эпох; у каждой: epoch, train_loss, train_accuracy, val_loss, val_accuracy, micro_f1, macro_f1,
                      balanced_accuracy, lr, lr_groups, backbone_frozen, grad_norm_mean, epoch_seconds, elapsed_seconds,
                      best_so_far, val_per_class_f1.
"""
from __future__ import annotations

import json
import math
import os
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def clean(obj):
    """Приводит к типам JSON: numpy -> python, NaN/inf -> None."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, (Path, torch.device)):
        return str(obj)
    return obj


def write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(doc), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)                         # атомарная замена: файл никогда не остаётся «наполовину записанным»


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=3)
        return out.stdout.strip() or None
    except Exception:
        return None


def collect_run_info(cfg: dict, prepared: dict, device: torch.device, model: torch.nn.Module,
                     optimizer: torch.optim.Optimizer, extra: dict) -> dict:
    train_cfg = cfg["train"]
    info = {
        "python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
        "device": str(device), "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_threads": torch.get_num_threads(), "git_commit": git_commit(), "seed": cfg["seed"],
        "n_classes": len(prepared["classes"]), "n_train": int(len(prepared["train_idx"])),
        "n_val": int(len(prepared["val_idx"])), "n_stack": int(len(prepared.get("stack_idx", []))),
        "image_size": cfg["data"]["size"], "batch_size": train_cfg["batch_size"], "epochs": train_cfg["epochs"],
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "optimizer": {"name": train_cfg["optimizer"], "weight_decay": train_cfg.get("weight_decay", 0.0),
                      "groups": [{"n_params": sum(p.numel() for p in g["params"]), "lr_max": g["lr"]}
                                 for g in optimizer.param_groups]},
        "scheduler": train_cfg.get("scheduler", "none"), "label_smoothing": train_cfg.get("label_smoothing", 0.0),
        "class_weight": train_cfg.get("class_weight", "none"), "select_by": train_cfg.get("select_by", "micro_f1"),
    }
    info.update(extra)
    return info


class RunLogger:
    """Пишет runs/<имя>/history.json после каждой эпохи."""

    def __init__(self, path: Path, cfg: dict):
        self.path = Path(path)
        self.doc = {"name": cfg["name"], "status": "not_started", "config": cfg, "history": []}

    def _flush(self) -> None:
        write_json(self.path, self.doc)

    def start(self, run_info: dict) -> None:
        self.doc.update(status="running", started_at=now(), run_info=run_info)
        self._flush()

    def epoch(self, record: dict) -> None:
        if not self.doc["history"] or self.doc["history"][-1] is not record:
            self.doc["history"].append(record)
        self.doc["epochs_logged"] = len(self.doc["history"])
        self._flush()

    def finish(self, result: dict) -> None:
        self.doc.update(
            status="finished", finished_at=now(), best_epoch=result["best_epoch"],
            best_micro_f1=result["best_micro_f1"], best_macro_f1=result["best_macro_f1"],
            select_by=result["select_by"], best_score=result["best_score"], parameters=result["parameters"],
            train_seconds=result["seconds"], device=result["device"], epochs_done=result["epochs_done"],
            weights_updated=result.get("weights_updated", True))
        self.doc["history"] = result["history"]
        self.doc.setdefault("run_info", result.get("run_info"))
        self._flush()

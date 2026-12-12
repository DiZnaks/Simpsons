"""Единый интерфейс «предсказателя» для моделей любого типа.

Любая модель (сейчас torch-сеть; новые типы регистрируются здесь) умеет одно: по uint8-картинкам (N, 3, S, S) вернуть вероятности (N, C).
Благодаря этому evaluate / predict / stack не зависят от типа модели.

Как добавить свой тип модели:
  1) написать класс-наследник Predictor в своём модуле и пометить его @register("мой_тип");
  2) добавить "мой_тип": ".мой_модуль" в _LAZY ниже;
  3) в stack.yaml указать у участника  type: мой_тип.
"""
from __future__ import annotations

import importlib

import numpy as np
import torch

from .data import MEAN, STD
from .model import build_model
from .utils import load_config

_REGISTRY: dict[str, type] = {}
_LAZY: dict[str, str] = {}          # тип -> модуль, который регистрирует предсказатель при импорте


def register(kind: str):
    def wrap(cls):
        _REGISTRY[kind] = cls
        return cls
    return wrap


class Predictor:
    """Базовый класс: подклассы реализуют _proba(images) -> np.ndarray (N, C)."""

    def __init__(self, cfg: dict, classes: list[str]):
        self.cfg = cfg
        self.classes = classes
        self.size = cfg["data"]["size"]
        self.tta = bool(cfg.get("predict", {}).get("tta", False))

    def _proba(self, images: torch.Tensor) -> np.ndarray:
        raise NotImplementedError

    def proba(self, images: torch.Tensor) -> np.ndarray:
        probs = self._proba(images)
        if self.tta:                                   # усреднение с горизонтальным отражением
            probs = (probs + self._proba(images.flip(-1))) / 2
        return probs


@register("torch")
class TorchPredictor(Predictor):
    def __init__(self, cfg: dict, weights: str, device: torch.device):
        checkpoint = torch.load(weights, map_location="cpu")
        super().__init__(cfg, checkpoint["classes"])
        self.device = device
        self.model = build_model(cfg["model"], len(self.classes))
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(device).eval()
        self.mean = torch.tensor(MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(STD).view(1, 3, 1, 1)

    @torch.no_grad()
    def _proba(self, images: torch.Tensor, batch: int = 256) -> np.ndarray:
        out = []
        for start in range(0, len(images), batch):
            x = (images[start:start + batch].float() / 255 - self.mean) / self.std
            out.append(self.model(x.to(self.device)).softmax(-1).cpu())
        return torch.cat(out).numpy()


def predictor_kind(cfg: dict, declared: str | None = None) -> str:
    if declared:
        return declared
    return "torch"


def build_predictor(config_path: str, weights_path: str, device: torch.device, declared: str | None = None):
    """Возвращает (предсказатель, конфиг). Тип берётся из declared или из model.type в конфиге."""
    cfg = load_config(config_path)
    kind = predictor_kind(cfg, declared)
    if kind not in _REGISTRY and kind in _LAZY:
        importlib.import_module(_LAZY[kind], package=__package__)
    if kind not in _REGISTRY:
        raise ValueError(f"Неизвестный тип модели '{kind}'. Доступны: {sorted(set(_REGISTRY) | set(_LAZY))}")
    return _REGISTRY[kind](cfg, weights_path, device), cfg

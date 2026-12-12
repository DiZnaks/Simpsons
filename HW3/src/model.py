"""Архитектура: собственная CNN из семинара 11 (ConvBlock + MaxPool + глобальный пулинг + линейная голова)."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class ConvBlock(nn.Module):
    """Две свёртки 3x3 (+ BatchNorm, ReLU), затем Dropout2d — как на семинаре."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1,
                 batch_norm=False, dropout=0.0, activation=nn.ReLU):
        super().__init__()
        norm1 = nn.BatchNorm2d(out_channels) if batch_norm else nn.Identity()
        norm2 = nn.BatchNorm2d(out_channels) if batch_norm else nn.Identity()
        regularizer = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding),
            norm1, activation(),
            nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding),
            norm2, activation(),
            regularizer,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.layers(images)


class SimpsonsCNN(nn.Module):
    """Блоки ConvBlock + MaxPool, глобальный average pooling и линейная голова."""

    def __init__(self, num_classes: int, widths=(32, 64, 128, 256), batch_norm=True,
                 dropout=0.1, head_dropout=0.3):
        super().__init__()
        blocks, channels = [], 3
        for width in widths:
            blocks += [ConvBlock(channels, width, batch_norm=batch_norm, dropout=dropout),
                       nn.MaxPool2d(2)]
            channels = width
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(head_dropout),
                                  nn.Linear(channels, num_classes))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(images)))


class ConvClassifier(nn.Module):
    """Архитектура «final»: блоки ConvBlock (первая свёртка со stride=2, без MaxPool) -> AdaptiveAvgPool2d(pool_size) ->
    полносвязная голова. Каналы растут как base_channels * channel_multiplier**i; dropout — Dropout2d в конце каждого блока."""

    def __init__(self, num_classes: int, num_blocks=4, base_channels=64, channel_multiplier=2, head_sizes=(128,),
                 pool_size=2, stride=2, batch_norm=True, dropout=0.15):
        super().__init__()
        blocks, channels = [], 3
        for index in range(num_blocks):
            out_channels = base_channels * channel_multiplier ** index
            blocks.append(ConvBlock(channels, out_channels, stride=stride, batch_norm=batch_norm, dropout=dropout))
            channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(pool_size)
        channels = channels * pool_size * pool_size
        head = [nn.Flatten()]
        for hidden in head_sizes:
            head += [nn.Linear(channels, hidden), nn.ReLU()]
            channels = hidden
        head.append(nn.Linear(channels, num_classes))
        self.head = nn.Sequential(*head)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(images)))


def build_model(model_cfg: dict, num_classes: int) -> nn.Module:
    """Собственная CNN: type 'cnn' (семинар 11) или 'conv_classifier' (архитектура final).
    Ключ model.init_from (веса предобучения) здесь игнорируется: его применяет train.fit."""
    kind = model_cfg["type"]
    if kind == "cnn":
        return SimpsonsCNN(num_classes, widths=tuple(model_cfg.get("widths", (32, 64, 128, 256))),
                           batch_norm=model_cfg.get("batch_norm", True),
                           dropout=model_cfg.get("dropout", 0.1),
                           head_dropout=model_cfg.get("head_dropout", 0.3))
    if kind == "conv_classifier":
        return ConvClassifier(num_classes, num_blocks=model_cfg.get("num_blocks", 4),
                              base_channels=model_cfg.get("base_channels", 64),
                              channel_multiplier=model_cfg.get("channel_multiplier", 2),
                              head_sizes=tuple(model_cfg.get("head_sizes", (128,))),
                              pool_size=model_cfg.get("pool_size", 2), stride=model_cfg.get("stride", 2),
                              batch_norm=model_cfg.get("batch_norm", True), dropout=model_cfg.get("dropout", 0.0))
    raise ValueError(f"Неизвестный тип модели: {kind} (поддерживаются 'cnn', 'conv_classifier')")


def load_backbone(model: nn.Module, checkpoint_path: str) -> None:
    """Копирует в модель только свёрточную часть (features.*) из предобученного чекпоинта; голова остаётся новой."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Нет весов предобучения {path}. Сначала: python -m src.run train --stages pretrain "
                                "(или python -m src.pretrain --config configs/pretrain_cifar10.yaml)")
    state = torch.load(path, map_location="cpu")["state_dict"]
    backbone = {k: v for k, v in state.items() if k.startswith("features.")}
    missing, unexpected = model.load_state_dict(backbone, strict=False)
    if unexpected or any(not k.startswith("head.") for k in missing):
        raise ValueError(f"Предобученная часть не подходит к модели: лишние {unexpected}, не хватает {missing}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

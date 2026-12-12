"""Данные: сканирование папок, стратифицированное разбиение, Dataset и преобразования."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def find_train_dir(data_root: str | Path) -> Path:
    """Ожидается data/train/train/<класс>/; допускается и data/train/<класс>/."""
    root = Path(data_root)
    for candidate in (root / "train" / "train", root / "train"):
        if candidate.is_dir() and any(p.is_dir() and any(p.iterdir()) for p in candidate.iterdir()):
            return candidate
    raise FileNotFoundError(f"Не найдена папка с обучающими классами в {root} (ожидается train/train/<класс>/)")


def find_test_dir(data_root: str | Path) -> Path:
    root = Path(data_root)
    for candidate in (root / "test" / "testset", root / "testset", root / "test"):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Не найдена папка с тестовыми изображениями в {root} (ожидается test/testset/)")


def find_sample_submission(data_root: str | Path) -> Path:
    root = Path(data_root)
    if (root / "sample_submission.csv").is_file():
        return root / "sample_submission.csv"
    found = sorted(root.rglob("sample_submission.csv"))
    if not found:
        raise FileNotFoundError(f"sample_submission.csv не найден в {root}")
    return found[0]


def scan_train(data_root: str | Path):
    """Пути, метки и список классов. Индекс класса = позиция имени в отсортированном списке папок."""
    train_dir = find_train_dir(data_root)
    classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    paths, labels = [], []
    for index, name in enumerate(classes):
        for file in sorted((train_dir / name).iterdir()):
            if file.suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(file)
                labels.append(index)
    return paths, np.asarray(labels, dtype=np.int64), classes


def stratified_split(labels: np.ndarray, val_fraction: float, seed: int):
    """Фиксированное разбиение: из каждого класса в валидацию уходит одна и та же доля."""
    rng = np.random.default_rng(seed)
    val_indices = []
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_fraction)))
        n_val = min(n_val, len(idx) - 1) if len(idx) > 1 else 0
        val_indices.extend(idx[:n_val])
    val_indices = np.sort(np.asarray(val_indices, dtype=np.int64))
    mask = np.ones(len(labels), dtype=bool)
    mask[val_indices] = False
    return np.flatnonzero(mask), val_indices


def split_indices(labels: np.ndarray, val_fraction: float, stack_fraction: float, seed: int):
    """train / val / stack. Все три части не пересекаются, из каждого класса берётся своя доля.

    train — обучение базовых моделей; val — выбор эпохи и гиперпараметров базовых моделей;
    stack — ТОЛЬКО обучение и оценка мета-модели стекинга (базовые модели её никогда не видят).
    При stack_fraction=0 совпадает со старым разбиением train/val."""
    if stack_fraction <= 0:
        train_idx, val_idx = stratified_split(labels, val_fraction, seed)
        return train_idx, val_idx, np.zeros(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "stack": []}
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        n = len(idx)
        if n >= 3:
            n_stack = min(max(1, int(round(n * stack_fraction))), n - 2)
            n_val = min(max(1, int(round(n * val_fraction))), n - n_stack - 1)
        else:                                   # совсем редкий класс: остаётся в train (+1 в val)
            n_stack, n_val = 0, (1 if n > 1 else 0)
        parts["stack"].extend(idx[:n_stack])
        parts["val"].extend(idx[n_stack:n_stack + n_val])
        parts["train"].extend(idx[n_stack + n_val:])
    return tuple(np.sort(np.asarray(parts[k], dtype=np.int64)) for k in ("train", "val", "stack"))


def load_resized(path: str | Path, size: int) -> torch.Tensor:
    """uint8-тензор 3 x size x size."""
    with Image.open(path) as image:
        image = image.convert("RGB").resize((size, size), Image.BILINEAR)
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)


def load_many(paths, size: int) -> torch.Tensor:
    return torch.stack([load_resized(p, size) for p in paths])


def build_transform(augment: dict | None, size: int | None = None) -> v2.Compose:
    """Аугментации (только для train) + приведение к float и нормализация."""
    ops = []
    if augment:
        if augment.get("crop_padding") and size:          # RandomCrop(size, padding=p, reflect) — как в семинаре 11
            ops.append(v2.RandomCrop(size, padding=augment["crop_padding"], padding_mode="reflect"))
        if augment.get("flip", True):
            ops.append(v2.RandomHorizontalFlip(0.5))
        shift, zoom, rotate = augment.get("translate", 0.0), augment.get("scale", 0.0), augment.get("rotate", 0)
        if shift or zoom or rotate:
            ops.append(v2.RandomAffine(degrees=rotate, translate=(shift, shift),
                                       scale=(1 - zoom, 1 + zoom)))
        brightness, contrast = augment.get("brightness", 0.0), augment.get("contrast", 0.0)
        saturation = augment.get("saturation", 0.0)
        if brightness or contrast or saturation:
            ops.append(v2.ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation))
    ops += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
    if augment and augment.get("erase", 0.0) > 0:
        ops.append(v2.RandomErasing(p=augment["erase"], value=0))
    return v2.Compose(ops)


class ImageTensorDataset(Dataset):
    """Хранит уже уменьшенные uint8-картинки в памяти; преобразование применяется на лету."""

    def __init__(self, images: torch.Tensor, labels: np.ndarray | None, transform):
        self.images = images
        self.labels = torch.as_tensor(labels if labels is not None else -np.ones(len(images)),
                                      dtype=torch.long)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        return self.transform(self.images[index]), self.labels[index]


def prepare_train_val(cfg: dict, data_root: str | Path) -> dict:
    """Читает train, делает фиксированное разбиение (seed и доля из конфига)."""
    size = cfg["data"]["size"]
    paths, labels, classes = scan_train(data_root)
    train_idx, val_idx, stack_idx = split_indices(labels, cfg["data"]["val_fraction"],
                                                  cfg["data"].get("stack_fraction", 0.0), cfg["seed"])

    # Кеш лежит в текущем каталоге, а не в данных: каталог данных может быть доступен только для чтения.
    cache = Path(".cache") / f"train_{size}_{len(paths)}.pt"
    images = None
    if cache.is_file():
        try:
            images = torch.load(cache)
            if len(images) != len(paths):
                images = None
        except Exception:
            images = None
    if images is None:
        images = load_many(paths, size)
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(images, cache)
        except OSError:
            pass
    return {"classes": classes, "images": images, "labels": labels,
            "train_idx": train_idx, "val_idx": val_idx, "stack_idx": stack_idx, "paths": paths}


def make_loaders(cfg: dict, prepared: dict):
    data_cfg, train_cfg = cfg["data"], cfg["train"]
    images, labels = prepared["images"], prepared["labels"]
    train_idx, val_idx = prepared["train_idx"], prepared["val_idx"]
    train_idx, val_idx = torch.from_numpy(train_idx), torch.from_numpy(val_idx)
    train_set = ImageTensorDataset(images[train_idx], labels[train_idx.numpy()],
                                   build_transform(data_cfg.get("augment"), data_cfg["size"]))
    val_set = ImageTensorDataset(images[val_idx], labels[val_idx.numpy()], build_transform(None))
    workers = data_cfg.get("num_workers", 0)
    train_loader = DataLoader(train_set, batch_size=train_cfg["batch_size"], shuffle=True,
                              drop_last=True, num_workers=workers, persistent_workers=workers > 0,
                              generator=torch.Generator().manual_seed(cfg["seed"]))
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False, num_workers=workers,
                            persistent_workers=workers > 0)
    return train_loader, val_loader


def make_val_loader(prepared: dict) -> DataLoader:
    """Только валидационная часть (для оценки и стекинга); размер картинок берётся из prepared."""
    idx = prepared["val_idx"]
    dataset = ImageTensorDataset(prepared["images"][torch.from_numpy(idx)], prepared["labels"][idx],
                                 build_transform(None))
    return DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)


def resolve_test_paths(data_root: str | Path, ids: list[str]) -> list[Path]:
    test_dir = find_test_dir(data_root)
    paths = []
    for name in ids:
        path = test_dir / name
        if not path.is_file():                       # Id может быть записан без расширения
            for suffix in (".jpg", ".jpeg", ".png", ".bmp"):
                if (test_dir / (name + suffix)).is_file():
                    path = test_dir / (name + suffix)
                    break
        paths.append(path)
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Не найдено {len(missing)} тестовых файлов, например {missing[0]}")
    return paths


def load_test_images(size: int, data_root: str | Path, ids: list[str]) -> torch.Tensor:
    """uint8-тензор (N, 3, size, size) в порядке Id из sample_submission.csv."""
    return load_many(resolve_test_paths(data_root, ids), size)


def make_test_loader(cfg: dict, data_root: str | Path, ids: list[str]) -> DataLoader:
    images = load_test_images(cfg["data"]["size"], data_root, ids)
    dataset = ImageTensorDataset(images, None, build_transform(None))
    return DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)

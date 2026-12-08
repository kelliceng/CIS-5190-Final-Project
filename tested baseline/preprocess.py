from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd
import torch
from PIL import Image
from torchvision import models, transforms
from dataclasses import dataclass
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = (224, 224)

_GLOBAL_NORM_STATS = None  # Populated on first prepare_data(...) call

def get_inference_transform() -> transforms.Compose:
    """Deterministic preprocessing used at inference time."""
    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ]
    )


@dataclass(frozen=True)
class NormalizationStats:
    lat_mean: float = 0.0
    lat_std: float = 1.0
    lon_mean: float = 0.0
    lon_std: float = 1.0



def _locate_csv(path: Path) -> Path:
    if path.is_file():
        if path.suffix.lower() != ".csv":
            raise ValueError(f"Expected a CSV file, got {path}")
        return path

    candidates = sorted(path.glob("*.csv"))
    if not candidates:
        candidates = sorted(path.rglob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No CSV file found under {path}")
    return candidates[0]


def _resolve_column(columns: List[str], aliases: List[str]) -> str:
    for alias in aliases:
        if alias in columns:
            return alias
    raise KeyError(f"Could not find any of the columns {aliases} in {columns}")


def prepare_data(path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Reads a directory (or CSV file) containing image paths and GPS coordinates.

    Expected CSV columns:
        - image_path / filepath / image: relative path to an RGB image.
        - Latitude / latitude
        - Longitude / longitude

    Returns:
        A tuple of stacked tensors so they can be fed directly into the model.
        Targets are RAW degrees. Global NormalizationStats are computed on the
        first call and cached for use by the model during training/eval.
    """

    data_path = Path(path)
    csv_path = _locate_csv(data_path)
    df = pd.read_csv(csv_path)

    columns = df.columns.tolist()
    image_col = _resolve_column(
        columns, ["image_path", "filepath", "image", "path", "file_name"]
    )
    lat_col = _resolve_column(columns, ["Latitude", "latitude", "lat"])
    lon_col = _resolve_column(columns, ["Longitude", "longitude", "lon"])

    transform = get_inference_transform()
    root = csv_path.parent
    inputs: List[torch.Tensor] = []
    targets: List[torch.Tensor] = []

    for _, row in df.iterrows():
        image_path = Path(str(row[image_col]))
        if not image_path.is_absolute():
            image_path = (root / image_path).resolve()
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = Image.open(image_path).convert("RGB")
        tensor = transform(image)

        inputs.append(tensor)
        targets.append(
            torch.tensor(
                [float(row[lat_col]), float(row[lon_col])], dtype=torch.float32
            )
        )

    if not inputs:
        raise ValueError(f"No samples found in {csv_path}")

    inputs_tensor = torch.stack(inputs)
    targets_tensor = torch.stack(targets)

    # Initialize global normalization stats once, from the first dataset seen
    global _GLOBAL_NORM_STATS
    if _GLOBAL_NORM_STATS is None:
        _GLOBAL_NORM_STATS = compute_norm_stats(targets_tensor)

    return inputs_tensor, targets_tensor


def compute_norm_stats(targets: torch.Tensor) -> NormalizationStats:
    lat = targets[:, 0]
    lon = targets[:, 1]
    lat_mean = float(lat.mean().item())
    lon_mean = float(lon.mean().item())
    lat_std = float(torch.clamp(lat.std(unbiased=False), min=1e-6).item())
    lon_std = float(torch.clamp(lon.std(unbiased=False), min=1e-6).item())
    return NormalizationStats(lat_mean=lat_mean, lat_std=lat_std, lon_mean=lon_mean, lon_std=lon_std)


def normalize_targets(targets: torch.Tensor, stats: NormalizationStats) -> torch.Tensor:
    means = torch.tensor([stats.lat_mean, stats.lon_mean], dtype=targets.dtype, device=targets.device)
    stds = torch.tensor([stats.lat_std, stats.lon_std], dtype=targets.dtype, device=targets.device)
    return (targets - means) / stds


def denormalize_preds(preds: torch.Tensor, stats: NormalizationStats) -> torch.Tensor:
    stds = torch.tensor([stats.lat_std, stats.lon_std], dtype=preds.dtype, device=preds.device)
    means = torch.tensor([stats.lat_mean, stats.lon_mean], dtype=preds.dtype, device=preds.device)
    return preds * stds + means


def denormalize_targets(targets: torch.Tensor, stats: NormalizationStats) -> torch.Tensor:
    return denormalize_preds(targets, stats)


def get_global_norm_stats() -> NormalizationStats:
    if _GLOBAL_NORM_STATS is None:
        # Fallback neutral stats if prepare_data hasn't been called yet
        return NormalizationStats()
    return _GLOBAL_NORM_STATS

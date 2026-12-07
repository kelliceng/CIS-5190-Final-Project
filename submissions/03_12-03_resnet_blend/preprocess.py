from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd
import torch
from PIL import Image, ImageOps
from torchvision import transforms
from dataclasses import dataclass

# Expected ImageNet values for pretrained ResNet
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = (224, 224)
DRAFT_SIZE = (448, 448)

def get_inference_transform() -> transforms.Compose:
    """Deterministic preprocessing used at inference time."""
    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            # Normalizes just once here, DONT NORMALIZE AGAIN
            # train.py feeds model these same normalized tensors
            transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ]
    )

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

def _load_image(path, transform):
            with Image.open(path) as img:
                img.draft("RGB", DRAFT_SIZE)
                img = ImageOps.exif_transpose(img)
                img = img.convert("RGB")
            return transform(img)

def prepare_data(path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Template preprocessing for leaderboard.

    Requirements:
    - Must read the provided data path at `path`.
    - Must return a tuple (X, y):
        X: a list of model-ready inputs (these must match what your model expects in predict(...))
        y: a list of ground-truth labels aligned with X (same length)

    Notes:
    - The evaluation backend will call this function with the shared validation data
    - Ensure the output format (types, shapes) of X matches your model's predict(...) inputs.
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

        tensor = _load_image(image_path, transform)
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

    return inputs_tensor, targets_tensor


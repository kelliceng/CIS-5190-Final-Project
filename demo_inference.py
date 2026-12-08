"""Thin adapter to the course's actual Img2GPS model and preprocessing contract.

Uses the same instantiate/load functions as eval_project_a.py. Uploaded images
are processed locally and do not become reference/training images.
"""
from __future__ import annotations

import csv
import importlib
import io
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def checkpoints(project_dir: Path) -> list[Path]:
    """Find local checkpoints; choose the one corresponding to the final model."""
    return sorted(
        (path for path in project_dir.glob("*") if path.suffix.lower() in {".pt", ".pth"}),
        key=lambda path: path.name.lower(),
    )


def load_project_model(project_dir: Path, checkpoint_path: Path) -> Any:
    """Load exactly as the supplied evaluation script does."""
    project_dir = project_dir.resolve()
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {checkpoint_path}")
    for filename in ("model.py", "preprocess.py", "eval_project_a.py"):
        if not (project_dir / filename).is_file():
            raise FileNotFoundError(f"Expected {filename} in {project_dir}")

    if str(project_dir) not in sys.path:
        sys.path.insert(0, str(project_dir))
    # This reuses the exact checkpoint key-normalization/loading behavior in
    # the class-provided local evaluator, including nested Model wrappers.
    evaluator = importlib.import_module("eval_project_a")
    model_module = importlib.import_module("model")
    model = evaluator._instantiate_model(
        model_module, weights_path_override="__pennguessr_demo_no_weights__.pth"
    )
    model = evaluator._load_checkpoint(model, str(checkpoint_path))

    # Retrieval models with empty galleries should fail before the first demo.
    inner = getattr(model, "model", model)
    if hasattr(inner, "reference_count") and int(inner.reference_count.item()) < 1:
        raise RuntimeError(
            "The checkpoint did not restore a reference gallery. Verify that it "
            "matches model.py and was generated after building the references."
        )
    return model


def prepare_uploaded_image(project_dir: Path, raw: bytes, filename: str) -> Any:
    """Run the team's actual preprocess.py, preserving the evaluator contract."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Upload a JPG, PNG, or WebP image.")
    if not raw:
        raise ValueError("The uploaded image is empty.")
    with Image.open(io.BytesIO(raw)) as image:
        image.verify()

    if str(project_dir.resolve()) not in sys.path:
        sys.path.insert(0, str(project_dir.resolve()))
    preprocess = importlib.import_module("preprocess")
    with tempfile.TemporaryDirectory(prefix="pennguessr_demo_") as folder:
        directory = Path(folder)
        image_name = "uploaded" + ext
        (directory / image_name).write_bytes(raw)  # preserves EXIF orientation
        csv_file = directory / "metadata.csv"
        with csv_file.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["image_path", "Latitude", "Longitude"]
            )
            writer.writeheader()
            # Hidden test locations are unavailable in the actual evaluator.
            writer.writerow({"image_path": image_name, "Latitude": 0, "Longitude": 0})
        X, _ = preprocess.prepare_data(str(csv_file))

    if len(X) != 1:
        raise RuntimeError(f"preprocess.prepare_data returned {len(X)} inputs, expected 1")
    return X[:1] if hasattr(X, "__getitem__") else [next(iter(X))]


def predict_location(model: Any, prepared_batch: Any) -> tuple[float, float, float]:
    """Run a single prediction and return (lat, lon, prediction milliseconds)."""
    import numpy as np
    import torch

    start = time.perf_counter()
    with torch.inference_mode():
        if hasattr(model, "predict"):
            output = model.predict(prepared_batch)
        else:
            output = model(prepared_batch)
    elapsed_ms = 1000 * (time.perf_counter() - start)

    if isinstance(output, torch.Tensor):
        output = output.detach().cpu().numpy()
    values = np.asarray(output, dtype=float)
    if values.size != 2:
        raise ValueError(f"Expected one [latitude, longitude] pair, got shape {values.shape}")
    lat, lon = (float(x) for x in values.reshape(-1))
    if not math.isfinite(lat) or not math.isfinite(lon) or abs(lat) > 90 or abs(lon) > 180:
        raise ValueError(f"Model produced invalid GPS coordinates: {lat}, {lon}")
    return lat, lon, elapsed_ms


def _degrees(values: Any, ref: str) -> float:
    d, m, s = values
    result = float(d) + float(m) / 60 + float(s) / 3600
    return -result if ref.upper() in ("S", "W") else result


def exif_gps(raw: bytes) -> tuple[float, float] | None:
    """Optional ground truth for the demo map; NEVER passed to the model."""
    try:
        with Image.open(io.BytesIO(raw)) as image:
            exif = image.getexif()
            gps = exif.get_ifd(34853) if exif else {}
        if not (1 in gps and 2 in gps and 3 in gps and 4 in gps):
            return None
        lat_ref, lon_ref = gps[1], gps[3]
        if isinstance(lat_ref, bytes):
            lat_ref = lat_ref.decode("ascii")
        if isinstance(lon_ref, bytes):
            lon_ref = lon_ref.decode("ascii")
        return _degrees(gps[2], str(lat_ref)), _degrees(gps[4], str(lon_ref))
    except (ValueError, TypeError, OSError, KeyError, ZeroDivisionError):
        return None


def haversine_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    radius = 6_371_000.0
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dlat = math.radians(b[0] - a[0])
    dlon = math.radians(b[1] - a[1])
    h = math.sin(dlat / 2)**2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2)**2
    return 2 * radius * math.asin(min(1.0, math.sqrt(max(0.0, h))))

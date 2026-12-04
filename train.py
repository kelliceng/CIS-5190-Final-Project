from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error

from model import DINOv2Retriever
from preprocess import prepare_data

def haversine_distance_meters(a: Iterable[float], b: Iterable[float]) -> float:
    lat1, lon1 = a
    lat2, lon2 = b
    radius = 6_371_000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    h = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * radius * math.asin(math.sqrt(h))


def batch_iterator(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int,
    shuffle: bool,
) -> Iterable[Tuple[torch.Tensor, torch.Tensor]]:
    count = inputs.size(0)
    indices = torch.randperm(count) if shuffle else torch.arange(count)
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        batch_idx = indices[start:stop]
        yield inputs[batch_idx], targets[batch_idx]

@torch.inference_mode()
def build_reference_database(
    model: DINOv2Retriever,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int,
    device: torch.device
) -> None:

    model.eval()
    all_embeddings = []

    for batch_inputs, _ in batch_iterator(
        inputs, targets, batch_size, shuffle=False
    ):
        images = batch_inputs.to(device)
        embeddings = model.encode(images)
        all_embeddings.append(embeddings.cpu())

    if not all_embeddings:
        raise ValueError("Training dataset is empty.")

    embeddings = torch.cat(all_embeddings, dim=0)
    model.set_reference_data(embeddings, targets)


def evaluate(
    # switched for dino
    model: DINOv2Retriever,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> dict:
    model.eval()
    preds, actuals, distances = [], [], []

    with torch.inference_mode():
        for batch_inputs, batch_targets in batch_iterator(
            inputs, targets, batch_size, shuffle=False
        ):
            images = batch_inputs.to(device)
            labels_deg = batch_targets.to(device)

            outputs_deg = model(images)
            outputs_np = outputs_deg.cpu().numpy()
            labels_np = labels_deg.cpu().numpy()

            preds.append(outputs_np)
            actuals.append(labels_np)

            for pred, actual in zip(outputs_np, labels_np):
                distances.append(
                    haversine_distance_meters(actual, pred)
                )

    preds_np = np.concatenate(preds, axis=0) if preds else np.empty((0, 2))
    actuals_np = np.concatenate(actuals, axis=0) if actuals else np.empty((0, 2))

    mae = mean_absolute_error(actuals_np, preds_np) if len(preds_np) else float("nan")

    rmse = (
        mean_squared_error(actuals_np, preds_np) ** 0.5
        if len(preds_np)
        else float("nan")
    )

    avg_distance = float(np.mean(distances)) if distances else float("nan")
    # Median and p90 show typical error and the size of large misses.
    median_distance = float(np.median(distances)) if distances else float("nan")
    p90_distance = float(np.percentile(distances, 90)) if distances else float("nan")

    return {
        "mae": mae,
        "rmse": rmse,
        "avg_distance_m": avg_distance,
        "median_distance_m": median_distance,
        "p90_distance_m": p90_distance
    }

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the DINOv2 GPS retrieval database."
    )

    parser.add_argument("--train-dir", default="train")
    parser.add_argument("--val-dir", default="val")
    parser.add_argument("--batch-size", type=int, default=16)

    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.07)

    # Ablations: compare CLS, global patch mean, and regional descriptors.
    parser.add_argument("--cls-weight", type=float, default=1.0)
    parser.add_argument("--patch-weight", type=float, default=1.0)
    parser.add_argument("--region-weight", type=float, default=1.0)
    parser.add_argument("--neighbor-radius-m", type=float, default=0.0)  # 0 disables filtering.

    parser.add_argument(
        "--output",
        default="dinov2_regions.pth",
        help="Checkpoint path.",
    )

    return parser.parse_args()

def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if Path(args.train_dir).resolve() == Path(args.val_dir).resolve():
        raise ValueError("Training and validation paths must differ")
    device = resolve_device()

    train_inputs, train_targets = prepare_data(args.train_dir)
    val_inputs, val_targets = prepare_data(args.val_dir)
    print(f"Training images: {len(train_inputs)}; validation images: {len(val_inputs)}; device: {device}")

    model = DINOv2Retriever(
        pretrained=True,
        top_k=args.top_k,
        temperature=args.temperature,
        cls_weight=args.cls_weight,
        patch_weight=args.patch_weight,
        region_weight=args.region_weight,
        neighbor_radius_m=args.neighbor_radius_m
    ).to(device)
    
    build_reference_database(
        model,
        train_inputs,
        train_targets,
        args.batch_size,
        device
    )

    metrics = evaluate(
        model,
        val_inputs,
        val_targets,
        args.batch_size,
        device
    )

    print(
        f"References: {int(model.reference_count.item())} "
        f"- val_mae: {metrics['mae']:.4f} "
        f"- val_rmse: {metrics['rmse']:.4f} "
        f"- val_avg_distance_m: {metrics['avg_distance_m']:.2f} "
        f"- val_median_distance_m: {metrics['median_distance_m']:.2f} "
        f"- val_p90_distance_m: {metrics['p90_distance_m']:.2f}"
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), output_path)

    print(f"Model saved to {output_path.resolve()}")

if __name__ == "__main__":
    main()
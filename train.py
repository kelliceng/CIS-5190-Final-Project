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


# GPS-supervised contrastive fine-tuning: learn to distinguish nearby-looking locations.
def gps_distance_matrix(coordinates: torch.Tensor) -> torch.Tensor:
    lat = torch.deg2rad(coordinates[:, 0])
    lon = torch.deg2rad(coordinates[:, 1])
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    h = (
        torch.sin(dlat / 2).square()
        + torch.cos(lat[:, None]) * torch.cos(lat[None, :])
        * torch.sin(dlon / 2).square()
    )
    return 2 * 6_371_000.0 * torch.asin(h.clamp(0, 1).sqrt())


def fine_tune_metric(
    model: DINOv2Retriever,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    batch_size: int,
    device: torch.device,
    epochs: int,
    lr: float,
    positive_radius_m: float,
    negative_radius_m: float,
    fine_tune_blocks: int,
    metric_temperature: float,
) -> None:
    if epochs <= 0:
        return
    if batch_size < 4 or batch_size % 2:
        raise ValueError("Metric training needs an even --batch-size >= 4")
    if not (0 < positive_radius_m < negative_radius_m):
        raise ValueError("Expected 0 < positive radius < negative radius")
    if not 0 <= fine_tune_blocks <= len(model.encoder.blocks):
        raise ValueError("Invalid --fine-tune-blocks")

    # Each training batch contains real positive pairs sampled using GPS labels.
    distances = gps_distance_matrix(targets.cpu().float())
    same_image = torch.eye(len(targets), dtype=torch.bool)
    positive_pairs = ((distances <= positive_radius_m) & ~same_image).triu(1).nonzero()
    if len(positive_pairs) == 0:
        raise ValueError("No positive GPS pairs: increase --positive-radius-m or add views")
    if not (distances >= negative_radius_m).any():
        raise ValueError("No negative GPS pairs: reduce --negative-radius-m")

    model.projection_enabled.fill_(1)
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    for block in model.encoder.blocks[-fine_tune_blocks:] if fine_tune_blocks else []:
        for parameter in block.parameters():
            parameter.requires_grad_(True)

    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    steps = max(1, len(inputs) // batch_size)
    updates = 0

    for epoch in range(epochs):
        model.train()
        losses = []
        for _ in range(steps):
            # Ensure two or more geographically distinct locations are represented.
            for _attempt in range(20):
                chosen = positive_pairs[torch.randint(len(positive_pairs), (batch_size // 2,))]
                indices = chosen.flatten()
                labels = targets[indices].to(device)
                separations = gps_distance_matrix(labels.float())
                positives = (separations <= positive_radius_m) & (
                    ~torch.eye(batch_size, device=device, dtype=torch.bool)
                )
                negatives = separations >= negative_radius_m
                valid_rows = positives.any(dim=1) & negatives.any(dim=1)
                if valid_rows.any():
                    break
            else:
                raise ValueError("Cannot form contrasting GPS batches; check label coverage")

            embeddings = model.encode(inputs[indices].to(device))
            scores = embeddings @ embeddings.T / metric_temperature
            usable_pairs = positives | negatives
            scores = scores - scores.max(dim=1, keepdim=True).values.detach()
            log_denom = torch.logsumexp(
                scores.masked_fill(~usable_pairs, -1e9), dim=1
            )
            pos_log_prob = (scores - log_denom[:, None]) * positives
            loss_per_image = -pos_log_prob.sum(dim=1) / positives.sum(dim=1).clamp_min(1)
            loss = loss_per_image[valid_rows].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            updates += 1
            losses.append(loss.item())
        print(f"Metric epoch {epoch + 1}/{epochs}: contrastive loss {np.mean(losses):.4f}")

    if updates == 0:
        raise RuntimeError("Metric training produced no optimizer updates")
    model.eval()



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

    # Patch-token aggregation; GeM emphasizes distinctive local activations.
    parser.add_argument("--pooling", choices=["mean", "gem"], default="gem")
    parser.add_argument("--gem-p", type=float, default=3.0)
    parser.add_argument("--intermediate-weight", type=float, default=0.0)
    parser.add_argument("--pretrained-weights", default=None,
                        help="Optional local official DINOv2-Base checkpoint")

    # Optional location-aware SupCon training, with backbone frozen by default.
    parser.add_argument("--metric-epochs", type=int, default=0)
    parser.add_argument("--metric-lr", type=float, default=1e-4)
    parser.add_argument("--positive-radius-m", type=float, default=5.0)
    parser.add_argument("--negative-radius-m", type=float, default=25.0)
    parser.add_argument("--fine-tune-blocks", type=int, default=0)
    parser.add_argument("--metric-temperature", type=float, default=0.07)

    parser.add_argument(
        "--output",
        default="dinov2_base_gem.pth",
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
    if args.batch_size < 1 or args.metric_epochs < 0 or args.metric_temperature <= 0:
        raise ValueError("Invalid batch size, metric epochs, or metric temperature")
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
        neighbor_radius_m=args.neighbor_radius_m,
        pooling=args.pooling,
        gem_p=args.gem_p,
        intermediate_weight=args.intermediate_weight,
        pretrained_path=args.pretrained_weights
    ).to(device)

    # Train the projection head (and optionally the last backbone blocks) first.
    fine_tune_metric(
        model, train_inputs, train_targets, args.batch_size, device,
        args.metric_epochs, args.metric_lr, args.positive_radius_m,
        args.negative_radius_m, args.fine_tune_blocks, args.metric_temperature
    )

    # Build gallery after metric training, so its features match the final encoder.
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
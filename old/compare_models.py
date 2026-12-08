"""
Compare ResNet-50 and DINOv2 retrieval side by side on our held-out photos.

Each model only sees the training photos (data/train.csv) and has to guess
the validation photos (data/val.csv), which come from spots it never saw.

Needs timm for DINOv2 (pip install timm). Takes a few minutes on a laptop.

Usage:
    python compare_models.py
"""
import importlib.util
import math
import sys

import torch
import torch.nn.functional as F
import timm
from torchvision import models

from model import knn_gps
from preprocess import prepare_data

BASELINE_DIR = "tested baseline"


def haversine_m(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance in meters between rows of [lat, lon] (same formula as the grader)."""
    a, b = torch.deg2rad(a.double()), torch.deg2rad(b.double())
    d = b - a
    h = torch.sin(d[:, 0] / 2) ** 2 + torch.cos(a[:, 0]) * torch.cos(b[:, 0]) * torch.sin(d[:, 1] / 2) ** 2
    return 2 * 6_371_000 * torch.asin(torch.sqrt(h))


@torch.no_grad()
def embed(net: torch.nn.Module, X: torch.Tensor) -> torch.Tensor:
    feats = [net(X[i:i + 32]) for i in range(0, len(X), 32)]
    return F.normalize(torch.cat(feats), dim=1)


def resnet50() -> torch.nn.Module:
    net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    net.fc = torch.nn.Identity()  # 2048-d features instead of classes
    return net.eval()


def dinov2() -> torch.nn.Module:
    # Same model Eevee used
    return timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True,
                             num_classes=0, img_size=224).eval()


@torch.no_grad()
def baseline_predictions(X: torch.Tensor) -> torch.Tensor:
    """Run the professor's baseline, loaded the same way the grader loads it."""
    sys.path.insert(0, ".")
    import eval_project_a as grader

    spec = importlib.util.spec_from_file_location("baseline", f"{BASELINE_DIR}/model.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["baseline"] = module
    spec.loader.exec_module(module)

    model = module.Model(weights_path="__no_weights__.pth")
    model.model.to("cpu")
    model.device = torch.device("cpu")
    grader._load_checkpoint(model, f"{BASELINE_DIR}/model.pth")
    return torch.tensor(model.predict(list(X)), dtype=torch.float64)


def main() -> None:
    X_train, y_train = prepare_data("data/train.csv")
    X_val, y_val = prepare_data("data/val.csv")
    y_train, y_val = y_train.double(), y_val.double()
    print(f"{len(X_train)} training photos, {len(X_val)} validation photos\n")

    print("Embedding photos with ResNet-50 and DINOv2...")
    feats = {}
    for name, net in [("ResNet-50", resnet50()), ("DINOv2", dinov2())]:
        feats[name] = (embed(net, X_train), embed(net, X_val))
    base = baseline_predictions(X_val)

    # (label, image model, matches, temperature, share of retrieval in the final guess)
    setups = [
        ("ResNet-50, 20 matches (version A)",    "ResNet-50", 20, 0.02, 1.0),
        ("DINOv2, 1 match (Eevee's setting)",    "DINOv2",     1, 0.07, 1.0),
        ("DINOv2, 20 matches",                   "DINOv2",    20, 0.02, 1.0),
        ("ResNet-50 + baseline 50/50 (model C)", "ResNet-50", 20, 0.02, 0.5),
        ("DINOv2 + baseline 50/50",              "DINOv2",    20, 0.02, 0.5),
    ]

    print(f"\n{'model':<40}{'mean':>8}{'median':>8}{'>100 m':>8}")
    for label, name, k, temperature, share in setups:
        train_feats, val_feats = feats[name]
        sims = val_feats @ train_feats.T
        guess = knn_gps(sims, y_train, k=k, temperature=temperature)
        guess = share * guess + (1 - share) * base  # blend with the baseline
        err = haversine_m(y_val, guess)
        print(f"{label:<40}{err.mean():8.1f}{err.median():8.1f}{int((err > 100).sum()):8d}")

    err = haversine_m(y_val, base)
    print(f"{'Professor baseline':<40}{err.mean():8.1f}{err.median():8.1f}{int((err > 100).sum()):8d}")


if __name__ == "__main__":
    main()

"""
Build the retrieval index from a CSV of photos and save it as a weights file.

Usage:
    python build_index.py --csv train/metadata.csv --output retrieval_model.pth
"""
import argparse

import torch
from torchvision import models

from model import INDEX_SIZE, Model
from preprocess import prepare_data


def load_imagenet_backbone(model: Model) -> None:
    pretrained = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    state = {k: v for k, v in pretrained.state_dict().items() if not k.startswith("fc.")}
    model.backbone.load_state_dict(state)


@torch.no_grad()
def embed_all(model: Model, X: torch.Tensor, batch_size: int = 32) -> torch.Tensor:
    feats = [model.embed(X[i:i + batch_size]) for i in range(0, len(X), batch_size)]
    return torch.cat(feats)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="train/metadata.csv")
    parser.add_argument("--output", default="retrieval_model.pth")
    args = parser.parse_args()

    X, y = prepare_data(args.csv)
    if len(X) != INDEX_SIZE:
        raise SystemExit(f"Found {len(X)} photos. Set INDEX_SIZE = {len(X)} in model.py and rerun.")

    model = Model()
    load_imagenet_backbone(model)
    model.eval()

    model.index_feats.copy_(embed_all(model, X))
    model.index_gps.copy_(y.double())

    torch.save(model.state_dict(), args.output)
    print(f"Saved index of {len(X)} photos to {args.output}")


if __name__ == "__main__":
    main()

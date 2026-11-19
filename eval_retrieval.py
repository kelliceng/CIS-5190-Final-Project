"""
Leave-one-out test for the retrieval model: each photo is predicted using only
the OTHER photos, so it can't just find itself.

--exclude-radius also hides photos within that many meters of the true spot,
which simulates a test photo taken somewhere you didn't photograph.

Usage:
    python eval_retrieval.py --csv train/metadata.csv
    python eval_retrieval.py --csv train/metadata.csv --exclude-radius 10
"""
import argparse

import pandas as pd
import torch

from build_index import embed_all, load_imagenet_backbone
from model import TOP_K, Model, knn_gps
from preprocess import _resolve_column, prepare_data


def haversine_m(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance in meters between [N, 2] lat/lon tensors (same formula as the grader)."""
    lat1, lon1, lat2, lon2 = (torch.deg2rad(t) for t in (a[:, 0], a[:, 1], b[:, 0], b[:, 1]))
    h = torch.sin((lat2 - lat1) / 2) ** 2 + torch.cos(lat1) * torch.cos(lat2) * torch.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * torch.asin(torch.sqrt(h))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="train/metadata.csv")
    parser.add_argument("--k", type=int, default=TOP_K)
    parser.add_argument("--exclude-radius", type=float, default=0.0)
    args = parser.parse_args()

    X, y = prepare_data(args.csv)
    gps = y.double()
    n = len(gps)

    df = pd.read_csv(args.csv)
    names = df[_resolve_column(df.columns.tolist(), ["image_path", "filepath", "image", "path", "file_name"])]

    model = Model()
    load_imagenet_backbone(model)
    model.eval()
    feats = embed_all(model, X)

    # Hide each photo from itself (and from photos within the radius)
    sims = feats @ feats.T
    pair_dists = haversine_m(gps.repeat_interleave(n, 0), gps.repeat(n, 1)).view(n, n)
    hidden = torch.eye(n, dtype=torch.bool) | (pair_dists < args.exclude_radius)
    sims[hidden] = float("-inf")

    has_candidates = ~hidden.all(dim=1)
    preds = knn_gps(sims[has_candidates], gps, k=args.k)
    errors = haversine_m(preds, gps[has_candidates])

    # Trivial baseline: guess the average location of the visible photos
    mean_preds = torch.stack([gps[~hidden[i]].mean(dim=0) for i in range(n) if has_candidates[i]])
    mean_errors = haversine_m(mean_preds, gps[has_candidates])

    print(f"{'photo':<16}{'retrieval (m)':>15}{'mean guess (m)':>16}")
    for name, err, mean_err in zip(names[has_candidates.numpy()], errors, mean_errors):
        print(f"{name:<16}{err:>15.1f}{mean_err:>16.1f}")

    skipped = n - int(has_candidates.sum())
    if skipped:
        print(f"\nSkipped {skipped} photo(s): nothing left outside the exclude radius.")
    print(f"\nRetrieval:  mean {errors.mean():.1f} m, median {errors.median():.1f} m")
    print(f"Mean guess: mean {mean_errors.mean():.1f} m, median {mean_errors.median():.1f} m")


if __name__ == "__main__":
    main()

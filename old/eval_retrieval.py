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
import math

import pandas as pd
import torch

from build_index import embed_all, load_imagenet_backbone
from model import TOP_K, Model, knn_gps
from preprocess import prepare_data

PATH_COLUMNS = ["image_path", "filepath", "image", "path", "file_name"]


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance in meters between two GPS points (same formula as the grader)."""
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(h))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="train/metadata.csv")
    parser.add_argument("--k", type=int, default=TOP_K)
    parser.add_argument("--exclude-radius", type=float, default=0.0)
    args = parser.parse_args()

    X, y = prepare_data(args.csv)
    gps = y.double()
    coords = gps.tolist()  # [[lat, lon], ...]

    df = pd.read_csv(args.csv)
    name_col = next(c for c in PATH_COLUMNS if c in df.columns)
    names = df[name_col].tolist()

    model = Model()
    load_imagenet_backbone(model)
    model.eval()
    feats = embed_all(model, X)

    retrieval_errors, mean_errors, skipped = [], [], 0
    print(f"{'photo':<16}{'retrieval (m)':>15}{'mean guess (m)':>16}")

    for i, (lat, lon) in enumerate(coords):
        # Photos the model is allowed to use: every OTHER photo outside the radius
        others = [
            j for j in range(len(coords))
            if j != i and haversine_m(lat, lon, *coords[j]) >= args.exclude_radius
        ]
        if not others:
            skipped += 1
            continue

        # Retrieval: compare this photo to the allowed ones and average their GPS
        sims = feats[i] @ feats[others].T
        pred_lat, pred_lon = knn_gps(sims.unsqueeze(0), gps[others], k=args.k)[0].tolist()
        retrieval_err = haversine_m(lat, lon, pred_lat, pred_lon)

        # Trivial baseline: guess the average location of the allowed photos
        avg_lat, avg_lon = gps[others].mean(dim=0).tolist()
        mean_err = haversine_m(lat, lon, avg_lat, avg_lon)

        retrieval_errors.append(retrieval_err)
        mean_errors.append(mean_err)
        print(f"{names[i]:<16}{retrieval_err:>15.1f}{mean_err:>16.1f}")

    if skipped:
        print(f"\nSkipped {skipped} photo(s): nothing left outside the exclude radius.")

    retrieval_errors, mean_errors = torch.tensor(retrieval_errors), torch.tensor(mean_errors)
    print(f"\nRetrieval:  mean {retrieval_errors.mean():.1f} m, median {retrieval_errors.median():.1f} m")
    print(f"Mean guess: mean {mean_errors.mean():.1f} m, median {mean_errors.median():.1f} m")


if __name__ == "__main__":
    main()

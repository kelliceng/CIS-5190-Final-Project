"""
Build the training CSVs from the photos in data/.

Reads GPS and time from each photo's EXIF, drops photos without GPS, groups
photos into "spots" (bursts taken without a long pause), and holds out whole
spots for validation so near-identical shots don't end up in both sets.

Writes data/all.csv, data/train.csv and data/val.csv.

Usage:
    python make_csv.py
    python make_csv.py --data-dir data --val-frac 0.2 --gap 8
"""
import argparse
import random
from datetime import datetime
from pathlib import Path

import pandas as pd
from PIL import Image

PHOTO_TYPES = {".jpg", ".jpeg", ".png"}
GPS_IFD, EXIF_IFD = 0x8825, 0x8769
TIME_TAKEN = 36867


def to_degrees(dms, ref) -> float:
    """EXIF stores (degrees, minutes, seconds); south and west are negative."""
    value = float(dms[0]) + float(dms[1]) / 60 + float(dms[2]) / 3600
    return -value if ref in ("S", "W") else value


def read_photo(path: Path) -> dict | None:
    exif = Image.open(path).getexif()
    gps = exif.get_ifd(GPS_IFD)
    if 2 not in gps or 4 not in gps:
        return None

    taken = exif.get_ifd(EXIF_IFD).get(TIME_TAKEN)
    return {
        "Latitude": to_degrees(gps[2], gps[1]),
        "Longitude": to_degrees(gps[4], gps[3]),
        "taken_at": datetime.strptime(taken, "%Y:%m:%d %H:%M:%S") if taken else pd.NaT,
        "gps_error_m": float(gps[31]) if 31 in gps else None,  # phone's own accuracy estimate
    }


def assign_spots(df: pd.DataFrame, gap_seconds: float) -> pd.Series:
    """
    Number the spots. Going through the photos in the order they were taken,
    a new spot starts when we reach a new folder or after a pause longer than
    gap_seconds (the photographer walked to the next spot).
    """
    spot_ids = {}
    spot = 0
    prev_folder, prev_time = None, None

    for idx, row in df.sort_values(["folder", "taken_at"]).iterrows():
        if row["folder"] != prev_folder:
            spot += 1
        elif (row["taken_at"] - prev_time).total_seconds() > gap_seconds:
            spot += 1
        spot_ids[idx] = spot
        prev_folder, prev_time = row["folder"], row["taken_at"]

    return pd.Series(spot_ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--gap", type=float, default=8, help="seconds of pause that starts a new spot")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    rows, skipped = [], []
    for path in sorted(data_dir.rglob("*")):
        if path.suffix.lower() not in PHOTO_TYPES:
            continue
        info = read_photo(path)
        if info is None:
            skipped.append(str(path.relative_to(data_dir)))
            continue
        # Paths are relative to the CSV's folder, which is how prepare_data finds them
        rows.append({"file_name": str(path.relative_to(data_dir)), "folder": path.parent.name, **info})

    df = pd.DataFrame(rows)
    df["spot_id"] = assign_spots(df, args.gap)

    # Hold out whole spots for validation
    spots = sorted(df["spot_id"].unique())
    random.Random(args.seed).shuffle(spots)
    val_spots = set(spots[: max(1, round(len(spots) * args.val_frac))])
    df["split"] = df["spot_id"].map(lambda s: "val" if s in val_spots else "train")

    df.to_csv(data_dir / "all.csv", index=False)
    df[df["split"] == "train"].to_csv(data_dir / "train.csv", index=False)
    df[df["split"] == "val"].to_csv(data_dir / "val.csv", index=False)

    print(f"Photos with GPS: {len(df)}, skipped (no GPS): {len(skipped)}")
    for name in skipped[:10]:
        print(f"  skipped {name}")
    print(f"Spots: {len(spots)} ({len(df) / len(spots):.1f} photos each on average)")
    print(f"Train: {(df['split'] == 'train').sum()} photos, Val: {(df['split'] == 'val').sum()} photos")
    print(f"Wrote {data_dir / 'all.csv'}, train.csv, val.csv")


if __name__ == "__main__":
    main()

from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageOps
from torchvision import transforms

# ImageNet mean/std (what the pretrained models expect)
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = (224, 224)


def get_inference_transform():
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),  # normalize only here, not in the model
    ])


def find_csv(path):
    # path can be the csv itself or a folder that has one
    if path.is_file():
        return path
    csvs = sorted(path.glob("*.csv")) or sorted(path.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV file found under {path}")
    return csvs[0]


def find_column(columns, names):
    # different csvs name columns differently
    for name in names:
        if name in columns:
            return name
    raise KeyError(f"Could not find any of {names} in {columns}")


def load_image(path, transform):
    with Image.open(path) as img:
        img.draft("RGB", (448, 448))    # loads big JPEGs faster
        img = ImageOps.exif_transpose(img)  # fix phone photo rotation
        img = img.convert("RGB")
    return transform(img)


def prepare_data(path):
    """Read the csv and return (images, GPS labels) as tensors."""
    csv_path = find_csv(Path(path))
    df = pd.read_csv(csv_path)
    cols = df.columns.tolist()
    image_col = find_column(cols, ["image_path", "filepath", "image", "path", "file_name"])
    lat_col = find_column(cols, ["Latitude", "latitude", "lat"])
    lon_col = find_column(cols, ["Longitude", "longitude", "lon"])

    transform = get_inference_transform()
    images, labels = [], []
    for _, row in df.iterrows():
        image_path = Path(str(row[image_col]))
        if not image_path.is_absolute():
            image_path = (csv_path.parent / image_path).resolve()  # paths are relative to the csv
        images.append(load_image(image_path, transform))
        labels.append(torch.tensor([float(row[lat_col]), float(row[lon_col])]))

    return torch.stack(images), torch.stack(labels)

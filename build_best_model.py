"""
Builds model.pth for our final model (DINOv2 + ResNet-50 + baseline).

It loads the pretrained weights, turns every photo in our dataset into features,
and saves weights + features + GPS into one model.pth for the leaderboard.

Usage:
    python build_best_model.py --folder submissions/11_12-07_tuned --csv data/index_1187.csv
"""
import argparse
import sys

import torch
from torchvision import models

DINO_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth"
BASELINE_PATH = "tested baseline/model.pth"

parser = argparse.ArgumentParser()
parser.add_argument("--folder", default="submissions/11_12-07_tuned")
parser.add_argument("--csv", default="data/index_1187.csv")
args = parser.parse_args()

# use the same model.py and preprocess.py we upload
sys.path.insert(0, args.folder)
from model import Model
from preprocess import prepare_data

model = Model().eval()

# load pretrained weights (downloaded once, only here, never at test time)
model.dino.load_state_dict(torch.hub.load_state_dict_from_url(DINO_URL, map_location="cpu"))
resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
resnet.fc = torch.nn.Identity()
model.resnet.load_state_dict(resnet.state_dict())

# professor's baseline (key names have an extra "backbone.backbone." in front)
state = torch.load(BASELINE_PATH, map_location="cpu", weights_only=True)
model.regressor.load_state_dict({k.replace("backbone.backbone.", ""): v for k, v in state.items()})

# turn every photo into features (16 at a time so we don't run out of memory)
X, y = prepare_data(args.csv)
if len(X) != model.index_gps.shape[0]:
    raise ValueError(f"{len(X)} photos but INDEX_SIZE is {model.index_gps.shape[0]}, update model.py")
print(f"Embedding {len(X)} photos...")
with torch.no_grad():
    model.index_dino.copy_(torch.cat([model.embed_dino(X[i:i + 16]) for i in range(0, len(X), 16)]))
    model.index_resnet.copy_(torch.cat([model.embed_resnet(X[i:i + 16]) for i in range(0, len(X), 16)]))
model.index_gps.copy_(y.double())

# save as float16 to make the file half as big (GPS stays full precision)
state = {k: (v.half() if v.is_floating_point() and k != "index_gps" else v)
         for k, v in model.state_dict().items()}
torch.save(state, f"{args.folder}/model.pth")
print(f"Saved {args.folder}/model.pth")

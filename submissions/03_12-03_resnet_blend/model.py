"""
Retrieval model for Img2GPS.

Instead of regressing coordinates, we embed every training photo with a
pretrained ResNet-50 and store (embedding, GPS) pairs inside the model.
At test time we find the most similar training photos and average their GPS,
weighted by similarity.

The final guess blends that with the professor's baseline regressor (course
starter weights), which never guesses very close but also rarely very far.
"""
from typing import Any, Iterable, List, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

# Must equal the number of photos in the index (build_index.py checks this).
# The grader only loads saved tensors whose shape matches, so this can't be dynamic.
INDEX_SIZE = 534
EMBED_DIM = 2048  # ResNet-50 feature size

TOP_K = 20
TEMPERATURE = 0.02  # lower = trust the closest match more

# Center of the course's own data (hard-coded in the professor's baseline model.py).
# When a test photo has no true match, a far-away look-alike can be 200 m off, so we
# pull every guess part of the way toward this center. 1.0 = no pull, 0.0 = always center.
COURSE_CENTER = (39.951938629150390, -75.19157409667969)
KEEP_LAT = 1.0
KEEP_LON = 1.0

# Share of the final guess that comes from retrieval; the rest comes from the
# baseline regressor. 1.0 = retrieval only.
RETRIEVAL_WEIGHT = 0.5

# The baseline regressor predicts standardized lat/lon; these undo that
# (copied from the professor's tested baseline/model.py).
BASELINE_MEAN = (39.951938629150390, -75.19157409667969)
BASELINE_STD = (0.0006589124677702785, 0.00034724801662378013)


def knn_gps(sims: torch.Tensor, gps: torch.Tensor, k: int = TOP_K,
            temperature: float = TEMPERATURE) -> torch.Tensor:
    """
    Predict GPS as a weighted average of the k most similar indexed photos.

    sims: [B, N] similarity of each query photo to each indexed photo (1 = identical)
    gps:  [N, 2] lat/lon of the indexed photos
    Returns [B, 2] predicted lat/lon.
    """
    # 1. Keep only the k best matches for each query photo
    k = min(k, sims.shape[1])
    top_sims, top_idx = sims.topk(k, dim=1)
    top_gps = gps[top_idx]  # [B, k, 2]

    # 2. Turn similarities into weights that add up to 1 (softmax).
    #    Dividing by a small temperature makes closer matches count much more:
    #    at 0.05, a match that is 0.05 more similar gets ~2.7x the weight.
    #    Use float64: float32 rounding here shifts predictions by ~0.5 m.
    weights = torch.softmax(top_sims.double() / temperature, dim=1)  # [B, k]

    # 3. Weighted average of their locations
    return (weights.unsqueeze(-1) * top_gps).sum(dim=1)


class Model(nn.Module):
    def __init__(self, weights_path: Optional[str] = None) -> None:
        super().__init__()
        # weights=None: the pretrained weights are saved in model.pth, no download needed
        self.backbone = models.resnet50(weights=None)
        self.backbone.fc = nn.Identity()  # output the 2048-d features instead of classes

        # The professor's baseline: ResNet-18 that outputs (lat, lon) directly
        self.regressor = models.resnet18(weights=None)
        self.regressor.fc = nn.Linear(512, 2)

        # Buffers are saved in the state_dict, so the index ships inside model.pth
        self.register_buffer("index_feats", torch.zeros(INDEX_SIZE, EMBED_DIM))
        self.register_buffer("index_gps", torch.zeros(INDEX_SIZE, 2, dtype=torch.float64))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        # x is already ImageNet-normalized by preprocess.py
        return F.normalize(self.backbone(x), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embed(x)

    @torch.no_grad()
    def predict(self, batch: Iterable[Any]) -> List[List[float]]:
        if not torch.any(self.index_gps):
            raise RuntimeError("Index is empty: model.pth didn't load. Check INDEX_SIZE.")

        x = batch if isinstance(batch, torch.Tensor) else torch.stack(list(batch))
        sims = self.embed(x) @ self.index_feats.T
        pred = knn_gps(sims, self.index_gps)

        # Pull toward the course center (does nothing when KEEP_LAT = KEEP_LON = 1.0)
        pred[:, 0] = KEEP_LAT * pred[:, 0] + (1 - KEEP_LAT) * COURSE_CENTER[0]
        pred[:, 1] = KEEP_LON * pred[:, 1] + (1 - KEEP_LON) * COURSE_CENTER[1]

        # Baseline guess, converted back from standardized units to degrees
        base = self.regressor(x).double()
        base = base * torch.tensor(BASELINE_STD, dtype=torch.float64) + torch.tensor(BASELINE_MEAN, dtype=torch.float64)

        pred = RETRIEVAL_WEIGHT * pred + (1 - RETRIEVAL_WEIGHT) * base
        return pred.tolist()


def get_model() -> Model:
    return Model()

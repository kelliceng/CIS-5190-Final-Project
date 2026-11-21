"""
Retrieval model for Img2GPS.

Instead of regressing coordinates, we embed every training photo with a
pretrained ResNet-18 and store (embedding, GPS) pairs inside the model.
At test time we find the most similar training photos and average their GPS,
weighted by similarity.
"""
from typing import Any, Iterable, List

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

# Must equal the number of photos in the index (build_index.py checks this).
# The grader only loads saved tensors whose shape matches, so this can't be dynamic.
INDEX_SIZE = 450
EMBED_DIM = 512

TOP_K = 5
TEMPERATURE = 0.05  # lower = trust the closest match more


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
    def __init__(self, weights_path: str | None = None) -> None:
        super().__init__()
        # weights=None: the pretrained weights are saved in model.pth, no download needed
        self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Identity()  # output the 512-d features instead of classes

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
        return knn_gps(sims, self.index_gps).tolist()


def get_model() -> Model:
    return Model()

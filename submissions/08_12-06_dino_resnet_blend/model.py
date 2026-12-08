"""
Best DINO version for Img2GPS.

1. Match the test photo against our 815 labeled photos using two image models:
   Eevee's DINOv2-Base features (70%) and ResNet-50 features (30%).
   DINO features use plain average pooling (beat GeM in our tests).
2. Average the GPS of the 5 best matches (closer matches count more).
3. Blend that 70/30 with the professor's baseline regressor, which rarely
   guesses very far off.

Everything is plain PyTorch/torchvision (no timm). All weights and the photo
index are stored in model.pth, so nothing is downloaded at test time.
"""
from typing import Any, Iterable, List, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

IMAGE_SIZE = (224, 224)

# Must equal the number of photos in the index (the grader only loads matching shapes)
INDEX_SIZE = 815
DINO_DIM = 6 * 768   # CLS + pooled patches + 4 regions, 768 each
RESNET_DIM = 2048

DINO_SHARE = 0.7        # similarity = 0.7 * DINO + 0.3 * ResNet-50
TOP_K = 5
TEMPERATURE = 0.02      # lower = trust the closest match more
RETRIEVAL_WEIGHT = 0.7  # final = 0.7 * matching + 0.3 * baseline

# Undo the baseline's standardized output (copied from the professor's baseline)
BASELINE_MEAN = (39.951938629150390, -75.19157409667969)
BASELINE_STD = (0.0006589124677702785, 0.00034724801662378013)


# Pure-PyTorch ViT-B/14 with state_dict keys matching the official DINOv2 checkpoint.
class _DINOv2Attention(nn.Module):
    def __init__(self, dim: int = 768, heads: int = 12) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.proj(x.transpose(1, 2).reshape(b, n, d))


class _DINOv2MLP(nn.Module):
    def __init__(self, dim: int = 768) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _DINOv2LayerScale(nn.Module):
    def __init__(self, dim: int = 768) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gamma * x


class _DINOv2Block(nn.Module):
    def __init__(self, dim: int = 768) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _DINOv2Attention(dim)
        self.ls1 = _DINOv2LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _DINOv2MLP(dim)
        self.ls2 = _DINOv2LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class _DINOv2PatchEmbed(nn.Module):
    def __init__(self, dim: int = 768) -> None:
        super().__init__()
        self.grid_size = (IMAGE_SIZE[0] // 14, IMAGE_SIZE[1] // 14)
        self.proj = nn.Conv2d(3, dim, kernel_size=14, stride=14)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class _DINOv2Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.num_features = 768  # ViT-B/14; 12 transformer blocks, 12 attention heads.
        self.patch_embed = _DINOv2PatchEmbed()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 768))
        self.mask_token = nn.Parameter(torch.zeros(1, 768))
        # Official pretrained positional embeddings are for 518x518 (37x37 patches).
        self.pos_embed = nn.Parameter(torch.zeros(1, 37 * 37 + 1, 768))
        self.blocks = nn.ModuleList([_DINOv2Block() for _ in range(12)])
        self.norm = nn.LayerNorm(768, eps=1e-6)

    def forward_features(self, images: torch.Tensor, need_intermediate: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        if images.shape[-2:] != IMAGE_SIZE:
            raise ValueError("The leaderboard requires 224x224 images")
        patches = self.patch_embed(images)
        b, n, d = patches.shape
        x = torch.cat([self.cls_token.expand(b, -1, -1), patches], dim=1)
        # Interpolate official 37x37 positional embeddings to the required 16x16 grid.
        pos = self.pos_embed[:, 1:].reshape(1, 37, 37, d).permute(0, 3, 1, 2)
        scale = ((self.patch_embed.grid_size[0] + 0.1) / 37,
                 (self.patch_embed.grid_size[1] + 0.1) / 37)
        pos = F.interpolate(pos.float(), scale_factor=scale, mode="bicubic")
        pos = pos.permute(0, 2, 3, 1).reshape(1, n, d)
        x = x + torch.cat([self.pos_embed[:, :1], pos], dim=1).to(x.dtype)
        intermediate = None
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i == 8 and need_intermediate:  # Optional extra spatial tokens, same pass.
                intermediate = x
        return self.norm(x), self.norm(intermediate) if intermediate is not None else None

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.forward_features(images)[0][:, 0]


def knn_gps(sims: torch.Tensor, gps: torch.Tensor) -> torch.Tensor:
    """Weighted average GPS of the TOP_K most similar index photos."""
    top_sims, top_idx = sims.topk(TOP_K, dim=1)
    weights = torch.softmax(top_sims.double() / TEMPERATURE, dim=1)  # float64 avoids ~0.5 m rounding
    return (weights.unsqueeze(-1) * gps[top_idx]).sum(dim=1)


class Model(nn.Module):
    def __init__(self, weights_path: Optional[str] = None) -> None:
        super().__init__()
        self.dino = _DINOv2Backbone()            # Eevee's DINOv2-Base
        self.resnet = models.resnet50(weights=None)
        self.resnet.fc = nn.Identity()           # 2048-d features instead of classes
        self.regressor = models.resnet18(weights=None)  # professor's baseline
        self.regressor.fc = nn.Linear(512, 2)

        # The photo index ships inside model.pth
        self.register_buffer("index_dino", torch.zeros(INDEX_SIZE, DINO_DIM))
        self.register_buffer("index_resnet", torch.zeros(INDEX_SIZE, RESNET_DIM))
        self.register_buffer("index_gps", torch.zeros(INDEX_SIZE, 2, dtype=torch.float64))

    def embed_dino(self, x: torch.Tensor) -> torch.Tensor:
        """Eevee's descriptor: CLS token + average of all patches + average of 4 regions."""
        tokens, _ = self.dino.forward_features(x)
        cls_token, patches = tokens[:, 0], tokens[:, 1:]
        b, n, d = patches.shape
        grid = patches.transpose(1, 2).reshape(b, d, 16, 16)
        whole = F.normalize(patches.mean(dim=1), dim=-1)
        regions = F.normalize(F.adaptive_avg_pool2d(grid, (2, 2)).flatten(2).transpose(1, 2), dim=-1)
        feats = torch.cat([F.normalize(cls_token, dim=-1), whole, regions.flatten(1) / 2], dim=1)
        return F.normalize(feats, dim=-1)

    def embed_resnet(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.resnet(x), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embed_dino(x)

    @torch.no_grad()
    def predict(self, batch: Iterable[Any]) -> List[List[float]]:
        if not torch.any(self.index_gps):
            raise RuntimeError("Index is empty: model.pth didn't load. Check INDEX_SIZE.")
        x = batch if isinstance(batch, torch.Tensor) else torch.stack(list(batch))
        x = x.float()

        sims = (DINO_SHARE * self.embed_dino(x) @ self.index_dino.float().T
                + (1 - DINO_SHARE) * self.embed_resnet(x) @ self.index_resnet.float().T)
        pred = knn_gps(sims, self.index_gps)

        base = self.regressor(x).double()
        base = base * torch.tensor(BASELINE_STD, dtype=torch.float64) + torch.tensor(BASELINE_MEAN, dtype=torch.float64)
        return (RETRIEVAL_WEIGHT * pred + (1 - RETRIEVAL_WEIGHT) * base).tolist()


def get_model() -> Model:
    return Model()

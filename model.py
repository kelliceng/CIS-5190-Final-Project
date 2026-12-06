from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, List, Sequence

import torch

# ImageOps extra utilities
from PIL import Image, ImageOps
from torch import nn
from torchvision import transforms

# Pure PyTorch DINOv2 backbone; no timm dependency at inference.
from torch.nn import functional as F

IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = (224, 224)  # Keep the required input resolution.
DEFAULT_WEIGHTS_PATH = Path(__file__).with_name("dinov2_base_gem.pth")

# dino model
MODEL_NAME = "dinov2_vitb14"
# Official Meta checkpoint; downloaded during training only, never by the evaluator.
PRETRAINED_URL = (
    "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/"
    "dinov2_vitb14_pretrain.pth"
)
MAX_REFERENCES = 2048

# proper sizing
def get_inference_transform() -> transforms.Compose:
    """Deterministic preprocessing used at inference time."""
    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ]
    )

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


# dino encoder
class DINOv2Retriever(nn.Module):

    def __init__(
        self,
        pretrained: bool = False,
        top_k: int = 1,
        temperature: float = 0.07,
        cls_weight: float = 1.0,
        patch_weight: float = 1.0,
        region_weight: float = 1.0,
        neighbor_radius_m: float = 0.0,
        pooling: str = "gem",
        gem_p: float = 3.0,
        intermediate_weight: float = 0.0,
        projection_dim: int = 128,
        pretrained_path: str | Path | None = None
    ) -> None:
        super().__init__()

        if top_k < 1 or temperature <= 0 or neighbor_radius_m < 0:
            raise ValueError("Expected top_k >= 1, temperature > 0, radius >= 0")
        if min(cls_weight, patch_weight, region_weight) < 0:
            raise ValueError("Feature weights cannot be negative")
        if cls_weight + patch_weight + region_weight == 0:
            raise ValueError("At least one feature weight must be positive")
        if pooling not in ("mean", "gem") or gem_p <= 0:
            raise ValueError("Expected pooling='mean' or 'gem' and gem_p > 0")
        if not 0 <= intermediate_weight <= 1 or projection_dim < 1:
            raise ValueError("Invalid intermediate weight or projection dimension")

        self.encoder = _DINOv2Backbone()
        if pretrained:
            # Download only during training; optional local file avoids repeat downloads.
            if pretrained_path:
                weights = torch.load(pretrained_path, map_location="cpu", weights_only=True)
            else:
                weights = torch.hub.load_state_dict_from_url(
                    PRETRAINED_URL, map_location="cpu", weights_only=True, progress=True
                )
            self.encoder.load_state_dict(weights, strict=True)

        # don't fully retrain
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

        # CLS + global patch pool + four spatial regions (six vectors total).
        feature_dim = 6 * self.encoder.num_features
        # Small residual projection head: optional GPS-supervised metric adaptation.
        self.projector = nn.Sequential(
            nn.Linear(feature_dim, projection_dim, bias=False),
            nn.GELU(),
            nn.Linear(projection_dim, feature_dim, bias=False),
        )
        nn.init.zeros_(self.projector[-1].weight)  # Starts as an identity residual.
        self.register_buffer("projection_enabled", torch.tensor(0, dtype=torch.long))
        self.register_buffer("pooling_mode", torch.tensor(1 if pooling == "gem" else 0))
        self.register_buffer("gem_p", torch.tensor(float(gem_p)))
        self.register_buffer("intermediate_weight", torch.tensor(float(intermediate_weight)))

        self.register_buffer(
            "reference_embeddings",
            torch.zeros(MAX_REFERENCES, feature_dim)
        )

        self.register_buffer(
            "reference_coordinates",
            torch.zeros(MAX_REFERENCES, 2)
        )

        self.register_buffer(
            "reference_count",
            torch.tensor(0, dtype=torch.long)
        )

        self.register_buffer(
            "retrieval_k",
            torch.tensor(top_k, dtype=torch.long)
        )

        self.register_buffer(
            "temperature",
            torch.tensor(float(temperature))
        )

        # Save descriptor weights and optional GPS filtering with the checkpoint.
        self.register_buffer(
            "descriptor_weights",
            torch.tensor([cls_weight, patch_weight, region_weight], dtype=torch.float32)
        )
        self.register_buffer(
            "neighbor_radius_m",
            torch.tensor(float(neighbor_radius_m))
        )

    # images to feature vectors
    def _pool(self, grid: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        if int(self.pooling_mode.item()) == 0:
            return F.adaptive_avg_pool2d(grid, size)
        # GeM pooling emphasizes distinctive local activations (including signed features).
        positive = F.softplus(grid).clamp_min(1e-6)
        p = self.gem_p.clamp_min(1e-3)
        return F.adaptive_avg_pool2d(positive.pow(p), size).pow(1.0 / p)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        # Final + optional intermediate patch tokens from one PyTorch forward pass.
        use_intermediate = float(self.intermediate_weight.item()) > 0
        tokens, intermediate = self.encoder.forward_features(images, use_intermediate)
        cls_token = tokens[:, 0, :]
        patches = tokens[:, 1:, :]
        if use_intermediate:
            mix = self.intermediate_weight
            patches = (1 - mix) * patches + mix * intermediate[:, 1:, :]

        batch_size, num_patches, dim = patches.shape
        grid_h, grid_w = self.encoder.patch_embed.grid_size
        if num_patches != grid_h * grid_w:
            raise RuntimeError("Unexpected DINOv2 patch layout")

        patch_grid = patches.transpose(1, 2).reshape(batch_size, dim, grid_h, grid_w)
        regions = self._pool(patch_grid, (2, 2))
        regions = regions.flatten(2).transpose(1, 2)
        patch_mean = self._pool(patch_grid, (1, 1)).flatten(1)

        cls_token = F.normalize(cls_token, dim=-1)
        patch_mean = F.normalize(patch_mean, dim=-1)
        regions = F.normalize(regions, dim=-1)

        # Preserve the existing balanced global/regional descriptor layout.
        weights = self.descriptor_weights.sqrt()
        features = torch.cat([
            cls_token * weights[0],
            patch_mean * weights[1],
            regions.flatten(1) * (weights[2] / 2.0),
        ], dim=1)
        features = F.normalize(features, dim=-1)
        if int(self.projection_enabled.item()):
            features = F.normalize(features + self.projector(features), dim=-1)
        return features

    @torch.no_grad()
    def set_reference_data(
        self,
        embeddings: torch.Tensor,
        coordinates: torch.Tensor
    ) -> None:

        if embeddings.ndim != 2 or coordinates.shape != (len(embeddings), 2):
            raise ValueError("Expected embeddings [N,D] and coordinates [N,2]")

        n = len(embeddings)

        if n == 0 or n > MAX_REFERENCES:
            raise ValueError(f"Invalid reference count: {n}")

        if embeddings.shape[1] != self.reference_embeddings.shape[1]:
            raise ValueError("Embedding dimension mismatch")

        if not torch.isfinite(embeddings).all() or not torch.isfinite(coordinates).all():
            raise ValueError("Reference data contains non-finite values")
        if torch.any(embeddings.norm(dim=1) < 1e-8):
            raise ValueError("Reference embeddings cannot be zero vectors")
        if torch.any(coordinates[:, 0].abs() > 90) or torch.any(coordinates[:, 1].abs() > 180):
            raise ValueError("GPS coordinates are out of range")

        self.reference_embeddings.zero_()
        self.reference_coordinates.zero_()

        self.reference_embeddings[:n].copy_(
            F.normalize(
                embeddings.to(self.reference_embeddings),
                dim=-1
            )
        )

        self.reference_coordinates[:n].copy_(
            coordinates.to(self.reference_coordinates)
        )

        self.reference_count.fill_(n)

    # coordinate prediction with nn
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        n = int(self.reference_count.item())

        if n < 1 or n > MAX_REFERENCES:
            raise RuntimeError("No valid reference gallery loaded. Run train.py first.")
        # Guard against partial loads of an older, incompatible checkpoint.
        if not torch.any(self.reference_embeddings[:n]):
            raise RuntimeError("Reference gallery missing or checkpoint incompatible")

        # encode query images
        query_embeddings = self.encode(images)

        # compare against stored reference embeddings
        similarities = (
            query_embeddings @ self.reference_embeddings[:n].T
        )

        # select the top-k nearest neighbors
        k = min(int(self.retrieval_k.item()), n)
        scores, indices = similarities.topk(k, dim=1)

        # retrieve the coordinates of neighbors
        candidates = self.reference_coordinates[indices]

        # Optionally discard candidates too far from the best visual match.
        if k > 1 and float(self.neighbor_radius_m.item()) > 0:
            anchor = candidates[:, :1, :]
            north_m = (candidates[..., 0] - anchor[..., 0]) * 111_195.0
            east_m = (
                (candidates[..., 1] - anchor[..., 1]) * 111_195.0
                * torch.cos(torch.deg2rad(anchor[..., 0]))
            )
            within_radius = north_m.square() + east_m.square() <= self.neighbor_radius_m.square()
            scores = scores.masked_fill(~within_radius, -1e9)

        # Weight neighbors by similarity
        weights = torch.softmax(
            scores / self.temperature,
            dim=1
        )

        # return weighted average GPS coordinates
        return (
            candidates * weights.unsqueeze(-1)
        ).sum(dim=1)

class Model(nn.Module):
    """
    Submission-ready model that mirrors the template requirements.
    """

    def __init__(
        self,
        weights_path: str | Path | None = None,
        device: str | torch.device | None = None,
        *args,
        **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)

        self.device = self._resolve_device(device)
        self.transform = get_inference_transform()

        self.model = DINOv2Retriever(pretrained=False).to(self.device)

        self._load_weights(weights_path)
        self.model.eval()

    @staticmethod
    def _resolve_device(device: str | torch.device | None) -> torch.device:
        if device is not None:
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _load_weights(self, weights_path: str | Path | None) -> None:
        path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS_PATH

        if not path.exists():
            return

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=True
        )

        state_dict = checkpoint.get("state_dict", checkpoint)

        state_dict = {
            key.removeprefix("model."): value
            for key, value in state_dict.items()
        }

        self.model.load_state_dict(state_dict, strict=True)

    def eval(self) -> Model:
        super().eval()
        return self

    def _prepare_tensor(self, sample: Any) -> torch.Tensor:
        if isinstance(sample, torch.Tensor):
            return sample
        
        if isinstance(sample, (str, Path)):
            with Image.open(sample) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                return self.transform(image)

        if isinstance(sample, Image.Image):
            image = ImageOps.exif_transpose(sample).convert("RGB")
            return self.transform(image)
        
        if isinstance(sample, dict):
            if "image" in sample:
                return self._prepare_tensor(sample["image"])
            if "input" in sample:
                return self._prepare_tensor(sample["input"])
        if isinstance(sample, Sequence) and sample:
            # Some pipelines pass tuples like (tensor, metadata)
            return self._prepare_tensor(sample[0])
        raise TypeError(f"Unsupported sample type: {type(sample)}")

    def predict(self, batch: Iterable[Any]) -> List[Any]:
        tensors = [
            self._prepare_tensor(sample)
            for sample in batch
        ]

        if not tensors:
            return []

        inputs = torch.stack(tensors).to(self.device)

        with torch.inference_mode():
            predictions = self.model(inputs)

        return predictions.cpu().tolist()

def get_model() -> Model:
    return Model()


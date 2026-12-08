from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, List, Sequence

import torch

# ImageOps extra utilities
from PIL import Image, ImageOps
from torch import nn
from torchvision import transforms

# pretrained DINOv2 vision transformer, pretrained weights
# PyTorch operations
from torch.nn import functional as F

IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = (224, 224)  # Keep the required input resolution.
DEFAULT_WEIGHTS_PATH = Path(__file__).with_name("dinov2_regions.pth")

# dino model
MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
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



# ---------------------------------------------------------------------------
# DINOv2 ViT-S/14 written in plain PyTorch, because the leaderboard doesn't have
# timm. Layer names match timm's, so the same weights load unchanged.
# ---------------------------------------------------------------------------
class _PatchEmbed(nn.Module):
    def __init__(self, dim: int, patch: int, img: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.grid_size = (img // patch, img // patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)  # [B, 256, dim]


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, d))


class _LayerScale(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _Attention(dim, heads)
        self.ls1 = _LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _Mlp(dim, dim * 4)
        self.ls2 = _LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class DINOv2Small(nn.Module):
    """Same interface the retriever uses from timm: forward_features, num_features, etc."""

    def __init__(self, dim: int = 384, depth: int = 12, heads: int = 6, patch: int = 14, img: int = 224) -> None:
        super().__init__()
        self.num_features = dim
        self.num_prefix_tokens = 1  # just the CLS token
        self.patch_embed = _PatchEmbed(dim, patch, img)
        num_patches = self.patch_embed.grid_size[0] * self.patch_embed.grid_size[1]
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        self.blocks = nn.Sequential(*[_Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], dim=1) + self.pos_embed
        return self.norm(self.blocks(x))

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
        neighbor_radius_m: float = 0.0
    ) -> None:
        super().__init__()

        if top_k < 1 or temperature <= 0 or neighbor_radius_m < 0:
            raise ValueError("Expected top_k >= 1, temperature > 0, radius >= 0")
        if min(cls_weight, patch_weight, region_weight) < 0:
            raise ValueError("Feature weights cannot be negative")
        if cls_weight + patch_weight + region_weight == 0:
            raise ValueError("At least one feature weight must be positive")

        # pretrained weights come from model.pth, so nothing is downloaded
        self.encoder = DINOv2Small(img=IMAGE_SIZE[0])

        # don't fully retrain
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

        # CLS + global patch mean + four spatial regions (six vectors total).
        feature_dim = 6 * self.encoder.num_features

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
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        # Keep DINOv2 patch tokens rather than only its final CLS summary.
        tokens = self.encoder.forward_features(images)
        cls_token = tokens[:, 0, :]
        patches = tokens[:, self.encoder.num_prefix_tokens:, :]

        batch_size, num_patches, dim = patches.shape
        grid_h, grid_w = self.encoder.patch_embed.grid_size
        if num_patches != grid_h * grid_w:
            raise RuntimeError("Unexpected DINOv2 patch layout")

        # Pool the 16x16 patch grid into four 2x2 spatial regions.
        patch_grid = patches.transpose(1, 2).reshape(batch_size, dim, grid_h, grid_w)
        regions = F.adaptive_avg_pool2d(patch_grid, (2, 2))
        regions = regions.flatten(2).transpose(1, 2)
        patch_mean = patches.mean(dim=1)

        cls_token = F.normalize(cls_token, dim=-1)
        patch_mean = F.normalize(patch_mean, dim=-1)
        regions = F.normalize(regions, dim=-1)

        # Balance global features against the four regions as one group.
        weights = self.descriptor_weights.sqrt()
        features = torch.cat([
            cls_token * weights[0],
            patch_mean * weights[1],
            regions.flatten(1) * (weights[2] / 2.0),
        ], dim=1)
        return F.normalize(features, dim=-1)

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


from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, List, Sequence

import torch

# ImageOps extra utilities
from PIL import Image, ImageOps
from torch import nn
from torchvision import transforms

# pretrained DINOv2 vision transformer, pretrained weights
import timm
# PyTorch operations
from torch.nn import functional as F

IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = (224, 224)
DEFAULT_WEIGHTS_PATH = Path(__file__).with_name("dinov2_retrieval.pth")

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

# dino encoder
class DINOv2Retriever(nn.Module):

    def __init__(
        self,
        pretrained: bool = False,
        top_k: int = 1,
        temperature: float = 0.07
    ) -> None:
        super().__init__()

        self.encoder = timm.create_model(
            MODEL_NAME,
            pretrained=pretrained,
            num_classes=0,
            img_size=IMAGE_SIZE[0]
        )

        # don't fully retrain
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

        feature_dim = self.encoder.num_features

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

    # images to feature vectors
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        features = self.encoder(images)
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

        if n == 0:
            raise RuntimeError("No reference images loaded.")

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


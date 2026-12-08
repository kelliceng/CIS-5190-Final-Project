"""
Img2GPS final model (leaderboard: 41.18 m).

Idea: find the photos in our dataset that look most like the test photo and
average their GPS, then mix that with the professor's baseline guess.
  - "looks like" = 70% DINOv2 features + 30% ResNet-50 features
  - final guess  = lookalike GPS and baseline GPS mixed per photo:
    50-100% lookalike depending on how much the top matches agree
"""
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

INDEX_SIZE = 1187  # number of photos in our index (must match model.pth)

# settings we tuned with leave-one-out on our photos
DINO_SHARE = 0.7        # how much DINO counts vs ResNet when comparing photos
TOP_K = 5               # use the 5 closest photos
TEMPERATURE = 0.02      # smaller = closest photo gets more weight

# how much to trust the lookalikes vs the baseline, per photo
MIN_WEIGHT = 0.5             # matches disagree: 50% lookalikes, 50% baseline
MAX_WEIGHT = 1.0             # matches agree: 100% lookalikes
GEO_SCALE_M = 150.0          # how spread out the matches can be before confidence drops
SIM_MARGIN_SCALE = 0.02      # score gap at which the best match clearly stands out
GEO_CONFIDENCE_SHARE = 0.8   # confidence = 80% match spread + 20% score gap

# baseline predicts normalized GPS, these undo it (from the professor's code)
BASELINE_MEAN = (39.951938629150390, -75.19157409667969)
BASELINE_STD = (0.0006589124677702785, 0.00034724801662378013)


# ---- DINOv2 (ViT-B/14) written in plain PyTorch since timm isn't allowed ----
# layer names match Meta's weight file so the weights load directly

class Attention(nn.Module):
    def __init__(self, dim=768, heads=12):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, d))


class MLP(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class LayerScale(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.gamma * x


class Block(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(dim)
        self.ls2 = LayerScale(dim)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=14, stride=14)  # 224x224 -> 16x16 patches

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class DINOv2(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 768))
        self.mask_token = nn.Parameter(torch.zeros(1, 768))  # not used, but it's in Meta's file
        self.pos_embed = nn.Parameter(torch.zeros(1, 37 * 37 + 1, 768))  # made for 518x518 images
        self.blocks = nn.ModuleList([Block() for _ in range(12)])
        self.norm = nn.LayerNorm(768, eps=1e-6)

    def forward(self, images):
        patches = self.patch_embed(images)
        b, n, d = patches.shape
        x = torch.cat([self.cls_token.expand(b, -1, -1), patches], dim=1)

        # resize position embeddings from a 37x37 grid to our 16x16 grid
        pos = self.pos_embed[:, 1:].reshape(1, 37, 37, d).permute(0, 3, 1, 2)
        pos = F.interpolate(pos, scale_factor=(16.1 / 37, 16.1 / 37), mode="bicubic")
        pos = pos.permute(0, 2, 3, 1).reshape(1, n, d)
        x = x + torch.cat([self.pos_embed[:, :1], pos], dim=1)

        for block in self.blocks:
            x = block(x)
        return self.norm(x)  # [batch, 1 + 256, 768]


# ---- our model ----

class Model(nn.Module):
    def __init__(self, weights_path=None):
        super().__init__()
        self.dino = DINOv2()
        self.resnet = models.resnet50(weights=None)
        self.resnet.fc = nn.Identity()  # remove classifier, keep 2048 features
        self.regressor = models.resnet18(weights=None)  # professor's baseline
        self.regressor.fc = nn.Linear(512, 2)

        # features + GPS of all our photos, saved inside model.pth
        self.register_buffer("index_dino", torch.zeros(INDEX_SIZE, 6 * 768))
        self.register_buffer("index_resnet", torch.zeros(INDEX_SIZE, 2048))
        self.register_buffer("index_gps", torch.zeros(INDEX_SIZE, 2, dtype=torch.float64))

    def embed_dino(self, x):
        # DINO features = CLS token + average of all patches + average of each image quarter
        tokens = self.dino(x)
        cls_token, patches = tokens[:, 0], tokens[:, 1:]
        b, n, d = patches.shape
        grid = patches.transpose(1, 2).reshape(b, d, 16, 16)
        whole = F.normalize(patches.mean(dim=1), dim=-1)
        quarters = F.normalize(F.adaptive_avg_pool2d(grid, (2, 2)).flatten(2).transpose(1, 2), dim=-1)
        feats = torch.cat([F.normalize(cls_token, dim=-1), whole, quarters.flatten(1) / 2], dim=1)
        return F.normalize(feats, dim=-1)

    def embed_resnet(self, x):
        return F.normalize(self.resnet(x), dim=-1)

    def forward(self, x):
        return self.embed_dino(x)

    @staticmethod
    def confidence(top_sims, candidate_gps):
        # how close are the top matches to the best one? (median ignores one faraway lookalike)
        anchor = candidate_gps[:, :1, :]
        offset = candidate_gps[:, 1:, :] - anchor
        north_m = offset[..., 0] * 111_195.0
        east_m = offset[..., 1] * 111_195.0 * torch.cos(torch.deg2rad(anchor[..., 0]))
        spread_m = torch.hypot(north_m, east_m).median(dim=1).values
        geo_confidence = torch.exp(-spread_m / GEO_SCALE_M)

        # how much better is the best match than the second best?
        margin = (top_sims[:, 0] - top_sims[:, 1]).double().clamp_min(0)
        similarity_confidence = 1.0 - torch.exp(-margin / SIM_MARGIN_SCALE)
        return GEO_CONFIDENCE_SHARE * geo_confidence + (1 - GEO_CONFIDENCE_SHARE) * similarity_confidence

    @torch.no_grad()
    def predict(self, batch):
        x = batch if isinstance(batch, torch.Tensor) else torch.stack(list(batch))
        x = x.float()

        # 1. similarity to every photo in our index (cosine similarity)
        sims = (DINO_SHARE * self.embed_dino(x) @ self.index_dino.float().T
                + (1 - DINO_SHARE) * self.embed_resnet(x) @ self.index_resnet.float().T)

        # 2. weighted average GPS of the 5 closest photos
        top_sims, top_idx = sims.topk(TOP_K, dim=1)
        weights = torch.softmax(top_sims.double() / TEMPERATURE, dim=1)  # double so GPS isn't rounded
        lookalike = (weights.unsqueeze(-1) * self.index_gps[top_idx]).sum(dim=1)

        # 3. baseline guess, converted back to real lat/lon
        base = self.regressor(x).double()
        base = base * torch.tensor(BASELINE_STD, dtype=torch.float64) + torch.tensor(BASELINE_MEAN, dtype=torch.float64)

        # 4. mix them: trust the lookalikes more when the top matches agree
        conf = self.confidence(top_sims, self.index_gps[top_idx])
        w = (MIN_WEIGHT + (MAX_WEIGHT - MIN_WEIGHT) * conf).unsqueeze(-1)
        return (w * lookalike + (1 - w) * base).tolist()


def get_model():
    return Model()

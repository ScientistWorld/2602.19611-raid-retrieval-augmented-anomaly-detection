"""Problem assets shared by every method: the frozen DINOv2-S backbone fixed by
the benchmark, cached image loading, and the output-map helper.

Preprocessing (identical for training and inference, for every method):
RGB image -> 256x256 (bicubic) -> bilinear upsampling to 448x448 -> ImageNet
normalisation -> frozen DINOv2 ViT-S/14 -> 1 CLS token + 32x32 patch tokens
(last layer, layer-normed, 384-d).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGE_SIZE = 256
FEATURE_SIZE = 448
PATCH = 14
GRID = FEATURE_SIZE // PATCH  # 32
TOKEN_DIM = 384
DEFAULT_MODEL_DIR = Path("data/downloads/dinov2-small")
DEFAULT_CACHE_DIR = Path("checkpoints/cache")
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_image_u8(path: Path, size: int = IMAGE_SIZE) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    return np.asarray(img, dtype=np.uint8)


def load_images_u8(root: Path, rel_paths: list[str], size: int = IMAGE_SIZE,
                   cache_dir: Path | None = DEFAULT_CACHE_DIR) -> torch.Tensor:
    """uint8 tensor [N, 3, size, size]; cached on disk (keyed by the path list)."""
    key = hashlib.sha1(("\n".join([str(root), str(size)] + list(rel_paths))).encode()).hexdigest()[:16]
    cache = cache_dir / f"images{size}_{key}.pt" if cache_dir is not None else None
    if cache is not None and cache.exists():
        return torch.load(cache)
    arr = np.stack([load_image_u8(root / p, size) for p in rel_paths])
    out = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        torch.save(out, tmp)
        tmp.replace(cache)
    return out


class DinoV2Backbone(torch.nn.Module):
    """Frozen DINOv2 ViT-S/14 returning raw (un-normalised) CLS and patch tokens."""

    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR) -> None:
        super().__init__()
        from transformers import Dinov2Model

        self.model = Dinov2Model.from_pretrained(str(model_dir), local_files_only=True)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", _MEAN.clone())
        self.register_buffer("std", _STD.clone())

    def train(self, mode: bool = True):  # always frozen / eval
        return super().train(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """images: [B, 3, H, W] in [0, 255] (uint8 or float). Returns
        cls [B, 384] and patches [B, GRID*GRID, 384] (float32)."""
        x = images.float() / 255.0
        x = F.interpolate(x, size=(FEATURE_SIZE, FEATURE_SIZE), mode="bilinear", align_corners=True)
        x = (x - self.mean) / self.std
        tokens = self.model(pixel_values=x).last_hidden_state.float()
        return tokens[:, 0], tokens[:, 1:1 + GRID * GRID]


def gaussian_blur(x: torch.Tensor, sigma: float = 4.0) -> torch.Tensor:
    """Separable Gaussian smoothing of [B, 1, H, W] maps (reflect padding)."""
    radius = int(4.0 * sigma + 0.5)
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="reflect"), k.view(1, 1, -1, 1))
    return x


def anomaly_maps_for_output(patch_maps: torch.Tensor, out_res: int = 64, sigma: float = 4.0) -> torch.Tensor:
    """Patch-grid maps [B, h, w] -> 256x256 bilinear upsampling, Gaussian sigma
    (at 256x256), then area pooling to ``out_res`` for compact storage."""
    x = F.interpolate(patch_maps[:, None].float(), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=True)
    if sigma > 0:
        x = gaussian_blur(x, sigma)
    if out_res != IMAGE_SIZE:
        x = F.adaptive_avg_pool2d(x, out_res)
    return x[:, 0]


def mean_top_fraction(patch_maps: torch.Tensor, fraction: float = 0.01) -> torch.Tensor:
    """Image score: mean of the top ``fraction`` cells of each patch-grid map."""
    flat = patch_maps.reshape(patch_maps.shape[0], -1)
    k = max(1, int(flat.shape[1] * fraction))
    return flat.topk(k, dim=1).values.mean(dim=1)


def write_predictions(path: Path, ids: list[str], image_scores, maps) -> None:
    """Append prediction records (one JSON line per test image)."""
    import json

    with path.open("a", encoding="utf-8") as fh:
        for iid, s, m in zip(ids, image_scores, maps):
            fh.write(json.dumps({
                "image": iid,
                "image_score": float(s),
                "score_map": np.round(np.asarray(m, dtype=np.float64), 6).tolist(),
            }) + "\n")

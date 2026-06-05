from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


def l2_normalize(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return F.normalize(x, p=2, dim=dim, eps=1e-6)


class PatchFeatureExtractor(nn.Module):
    """Deterministic patch-token extractor used for the smoke reproduction.

    RAID uses frozen DINOv2 ViT CLS and patch tokens. This module exposes the
    same token interface for the synthetic smoke run. It uses fixed RGB,
    gradient, and local-contrast patch statistics instead of random weights so
    the retrieval memory has a meaningful normality signal.
    """

    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.dim = dim
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        sobel_y = sobel_x.t()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        freq = torch.arange(1, 8, dtype=torch.float32)
        self.register_buffer("freq", freq)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
        patch = 14
        h = images.shape[-2] // patch
        w = images.shape[-1] // patch
        images = images[..., : h * patch, : w * patch]
        rgb = F.avg_pool2d(images, patch, stride=patch)
        gx = F.conv2d(images, self.sobel_x, padding=1, groups=3)
        gy = F.conv2d(images, self.sobel_y, padding=1, groups=3)
        grad = F.avg_pool2d(torch.sqrt(gx.square() + gy.square() + 1e-6), patch, stride=patch)
        sq = F.avg_pool2d(images.square(), patch, stride=patch)
        contrast = torch.sqrt((sq - rgb.square()).clamp_min(0.0) + 1e-6)
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=images.device),
            torch.linspace(-1.0, 1.0, w, device=images.device),
            indexing="ij",
        )
        coords = torch.stack([xx, yy], dim=0).expand(images.shape[0], -1, -1, -1)
        base = torch.cat([rgb, grad, contrast, coords], dim=1)
        channels = [base]
        for f in self.freq:
            channels.append(torch.sin(base[:, :3] * f * torch.pi))
            channels.append(torch.cos(base[:, :3] * f * torch.pi))
        fmap = torch.cat(channels, dim=1)
        if fmap.shape[1] < self.dim:
            reps = (self.dim + fmap.shape[1] - 1) // fmap.shape[1]
            fmap = fmap.repeat(1, reps, 1, 1)
        fmap = fmap[:, : self.dim]
        patches = fmap.flatten(2).transpose(1, 2)
        cls = patches.mean(dim=1)
        return l2_normalize(cls), l2_normalize(patches), (h, w)


class DinoV2FeatureExtractor(nn.Module):
    """Frozen DINOv2 ViT token extractor used by the paper."""

    def __init__(self, model_dir: str = "data/downloads/dinov2-small") -> None:
        super().__init__()
        from transformers import Dinov2Model

        self.model = Dinov2Model.from_pretrained(model_dir, local_files_only=True)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
        patch = 14
        h = images.shape[-2] // patch
        w = images.shape[-1] // patch
        images = images[..., : h * patch, : w * patch]
        images = (images - self.mean) / self.std
        out = self.model(pixel_values=images)
        tokens = out.last_hidden_state
        cls = tokens[:, 0]
        patches = tokens[:, 1 : 1 + h * w]
        return l2_normalize(cls), l2_normalize(patches), (h, w)


@dataclass
class RetrievalIndex:
    class_prototypes: torch.Tensor
    semantic_prototypes: list[torch.Tensor]
    instance_groups: list[list[torch.Tensor]]
    class_names: list[str]
    grid: tuple[int, int]
    k_instances: int
    k_semantic: int


def _simple_kmeans(tokens: torch.Tensor, k: int, iters: int = 12) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = l2_normalize(tokens)
    k = min(k, tokens.shape[0])
    centroids = tokens[torch.linspace(0, tokens.shape[0] - 1, k, device=tokens.device).long()].clone()
    labels = torch.zeros(tokens.shape[0], dtype=torch.long, device=tokens.device)
    for _ in range(iters):
        labels = (tokens @ centroids.t()).argmax(dim=1)
        new = []
        for idx in range(k):
            members = tokens[labels == idx]
            new.append(members.mean(dim=0) if len(members) else centroids[idx])
        centroids = l2_normalize(torch.stack(new, dim=0))
    return centroids, labels


def build_index(
    cls_tokens: torch.Tensor,
    patch_tokens: torch.Tensor,
    grid: tuple[int, int],
    *,
    class_ids: list[str] | None = None,
    n_class_prototypes: int | None = None,
    n_semantic: int = 8,
    k_instances: int = 8,
    k_semantic: int = 3,
) -> RetrievalIndex:
    """Build RAID's class -> semantic -> instance retrieval hierarchy."""

    cls_tokens = l2_normalize(cls_tokens)
    patch_tokens = l2_normalize(patch_tokens)
    if class_ids is not None:
        names = sorted(set(class_ids))
        encoded = torch.tensor([names.index(item) for item in class_ids], device=cls_tokens.device)
        class_proto = []
        for idx in range(len(names)):
            members = cls_tokens[encoded == idx]
            class_proto.append(members.mean(dim=0) if len(members) else cls_tokens.mean(dim=0))
        class_prototypes = l2_normalize(torch.stack(class_proto, dim=0))
        class_labels = encoded
    else:
        n_classes = n_class_prototypes or 1
        class_prototypes, class_labels = _simple_kmeans(cls_tokens, n_classes)
        names = [f"class_{idx}" for idx in range(class_prototypes.shape[0])]

    semantic_by_class: list[torch.Tensor] = []
    groups_by_class: list[list[torch.Tensor]] = []
    flat_all = patch_tokens.reshape(-1, patch_tokens.shape[-1])
    for class_idx in range(class_prototypes.shape[0]):
        class_patches = patch_tokens[class_labels == class_idx]
        flat = class_patches.reshape(-1, patch_tokens.shape[-1]) if len(class_patches) else flat_all
        semantic, labels = _simple_kmeans(flat, n_semantic)
        class_groups: list[torch.Tensor] = []
        for sem_idx in range(semantic.shape[0]):
            group = flat[labels == sem_idx]
            class_groups.append(group if len(group) else flat)
        semantic_by_class.append(semantic)
        groups_by_class.append(class_groups)
    return RetrievalIndex(class_prototypes, semantic_by_class, groups_by_class, names, grid, k_instances, k_semantic)


def retrieve_cost_volume(cls_tokens: torch.Tensor, patches: torch.Tensor, index: RetrievalIndex) -> tuple[torch.Tensor, torch.Tensor]:
    """Return RAID cost volume and semantic guidance tokens.

    Each query image is assigned to the nearest class prototype from its CLS
    token. Query patches then retrieve top semantic prototypes inside that
    class and search only the instance-token groups attached to those semantics.
    """

    b, n, d = patches.shape
    cls_tokens = l2_normalize(cls_tokens)
    patches = l2_normalize(patches)
    class_idx = (cls_tokens @ index.class_prototypes.t()).argmax(dim=1)
    costs, guidance = [], []
    for batch in range(b):
        cls = int(class_idx[batch])
        semantic = index.semantic_prototypes[cls]
        groups = index.instance_groups[cls]
        sem_scores = patches[batch] @ semantic.t()
        top_sem = sem_scores.topk(min(index.k_semantic, semantic.shape[0]), dim=-1).indices
        batch_cost, batch_guidance = [], []
        for pos in range(n):
            q = patches[batch, pos]
            best_scores = []
            for sem_idx in top_sem[pos]:
                group = l2_normalize(groups[int(sem_idx)])
                sims = group @ q
                best_scores.append(sims.topk(min(index.k_instances, sims.numel())).values)
            sims = torch.cat(best_scores)
            top = sims.topk(min(index.k_instances, sims.numel())).values
            if top.numel() < index.k_instances:
                top = F.pad(top, (0, index.k_instances - top.numel()), value=float(top.min()))
            batch_cost.append(1.0 - top[: index.k_instances])
            batch_guidance.append(semantic[int(top_sem[pos, 0])])
        batch_cost = torch.stack(batch_cost).t().reshape(index.k_instances, *index.grid)
        batch_guidance = torch.stack(batch_guidance).t().reshape(d, *index.grid)
        costs.append(batch_cost)
        guidance.append(batch_guidance)
    return torch.stack(costs, 0), torch.stack(guidance, 0)


class ConvExpert(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class GuidanceMoE(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 64, experts: int = 3) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, hidden, 1)
        self.router = nn.Conv2d(hidden, experts, 1)
        self.experts = nn.ModuleList([ConvExpert(hidden) for _ in range(experts)])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.proj(x)
        logits = self.router(x)
        top = logits.topk(k=min(2, logits.shape[1]), dim=1)
        sparse = torch.full_like(logits, -1e9).scatter_(1, top.indices, top.values)
        weights = sparse.softmax(dim=1)
        out = torch.stack([expert(x) for expert in self.experts], dim=1)
        return (out * weights.unsqueeze(2)).sum(dim=1), weights


class CostExpert(nn.Module):
    def __init__(self, k: int, guidance: int, beta: float = 0.1, residual_scale: float = 1.0) -> None:
        super().__init__()
        self.beta = beta
        self.residual_scale = residual_scale
        self.q = nn.Conv2d(guidance, k, 1)
        self.key = nn.Conv2d(k, k, 1)
        self.val = nn.Conv2d(k, k, 1)
        self.conf = nn.Sequential(nn.Conv2d(k, k, 3, padding=1), nn.GELU(), nn.Conv2d(k, k, 1), nn.Sigmoid())
        self.conv = nn.Sequential(nn.Conv2d(k, k, 3, padding=1), nn.GELU(), nn.Conv2d(k, k, 3, padding=1))
        self.out = nn.Conv2d(k, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, cost: torch.Tensor, guidance: torch.Tensor) -> torch.Tensor:
        b, k, h, w = cost.shape
        q = self.q(guidance).flatten(2).transpose(1, 2)
        key = self.key(cost).flatten(2)
        val = self.val(cost).flatten(2).transpose(1, 2)
        attn = torch.softmax((q @ key) / (k ** 0.5), dim=-1)
        cross = (attn @ val).transpose(1, 2).reshape(b, k, h, w)
        conv = self.conv(cost) * self.conf(cost)
        base = cost.min(dim=1, keepdim=True).values
        flat = base.flatten(1)
        lo = flat.min(dim=1).values[:, None, None, None]
        hi = flat.max(dim=1).values[:, None, None, None]
        base = (base - lo) / (hi - lo + 1e-6)
        base_logit = torch.logit(base.clamp(1e-4, 1.0 - 1e-4))
        return base_logit + self.residual_scale * self.out(cross + self.beta * conv)


class GuidedCostMoE(nn.Module):
    def __init__(self, token_dim: int, k: int, hidden: int = 64, experts: int = 3, residual_scale: float = 1.0) -> None:
        super().__init__()
        self.residual_scale = residual_scale
        self.guidance = GuidanceMoE(token_dim * 2, hidden=hidden, experts=experts)
        self.router = nn.Conv2d(hidden + k, experts, 1)
        self.experts = nn.ModuleList([CostExpert(k, hidden, residual_scale=residual_scale) for _ in range(experts)])

    def forward(self, query_tokens: torch.Tensor, semantic_tokens: torch.Tensor, cost: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fused, sparse_weights = self.guidance(torch.cat([query_tokens, semantic_tokens], dim=1))
        weights = torch.softmax(self.router(torch.cat([cost, fused], dim=1)), dim=1)
        maps = torch.stack([expert(cost, fused) for expert in self.experts], dim=1)
        return (maps * weights.unsqueeze(2)).sum(dim=1), sparse_weights

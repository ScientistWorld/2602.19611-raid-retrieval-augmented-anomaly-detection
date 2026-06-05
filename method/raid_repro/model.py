from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


def l2_normalize(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return F.normalize(x, p=2, dim=dim, eps=1e-6)


class PatchFeatureExtractor(nn.Module):
    """Small frozen patch-token extractor used for the smoke reproduction.

    RAID uses frozen DINOv2 ViT CLS and patch tokens. This module exposes the
    same token interface for the synthetic smoke run while the environment also
    records DINOv2 download instructions for scale-up experiments.
    """

    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 7, stride=2, padding=3),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, dim, 7, stride=2, padding=3),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.AvgPool2d(4),
        )
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
        fmap = self.net(images)
        b, c, h, w = fmap.shape
        patches = fmap.flatten(2).transpose(1, 2)
        cls = fmap.mean(dim=(2, 3))
        return l2_normalize(cls), l2_normalize(patches), (h, w)


@dataclass
class RetrievalIndex:
    class_prototypes: torch.Tensor
    semantic_prototypes: torch.Tensor
    instance_groups: list[torch.Tensor]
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
    n_semantic: int = 8,
    k_instances: int = 8,
    k_semantic: int = 3,
) -> RetrievalIndex:
    class_proto = l2_normalize(cls_tokens.mean(dim=0, keepdim=True))
    flat = patch_tokens.reshape(-1, patch_tokens.shape[-1])
    semantic, labels = _simple_kmeans(flat, n_semantic)
    groups: list[torch.Tensor] = []
    for idx in range(semantic.shape[0]):
        group = flat[labels == idx]
        groups.append(group if len(group) else flat)
    return RetrievalIndex(class_proto, semantic, groups, grid, k_instances, k_semantic)


def retrieve_cost_volume(patches: torch.Tensor, index: RetrievalIndex) -> tuple[torch.Tensor, torch.Tensor]:
    """Return RAID cost volume and semantic guidance tokens.

    For each query patch, select top semantic prototypes, search only their
    assigned instance-token groups, and keep top-K cosine distances.
    """

    b, n, d = patches.shape
    patches = l2_normalize(patches)
    sem_scores = patches @ index.semantic_prototypes.t()
    top_sem = sem_scores.topk(min(index.k_semantic, index.semantic_prototypes.shape[0]), dim=-1).indices
    costs, guidance = [], []
    for batch in range(b):
        batch_cost, batch_guidance = [], []
        for pos in range(n):
            q = patches[batch, pos]
            best_scores = []
            for sem_idx in top_sem[batch, pos]:
                group = l2_normalize(index.instance_groups[int(sem_idx)])
                sims = group @ q
                best_scores.append(sims.topk(min(index.k_instances, sims.numel())).values)
            sims = torch.cat(best_scores)
            top = sims.topk(min(index.k_instances, sims.numel())).values
            if top.numel() < index.k_instances:
                top = F.pad(top, (0, index.k_instances - top.numel()), value=float(top.min()))
            batch_cost.append(1.0 - top[: index.k_instances])
            batch_guidance.append(index.semantic_prototypes[int(top_sem[batch, pos, 0])])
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
    def __init__(self, k: int, guidance: int, beta: float = 0.1) -> None:
        super().__init__()
        self.beta = beta
        self.q = nn.Conv2d(guidance, k, 1)
        self.key = nn.Conv2d(k, k, 1)
        self.val = nn.Conv2d(k, k, 1)
        self.conf = nn.Sequential(nn.Conv2d(k, k, 3, padding=1), nn.GELU(), nn.Conv2d(k, k, 1), nn.Sigmoid())
        self.conv = nn.Sequential(nn.Conv2d(k, k, 3, padding=1), nn.GELU(), nn.Conv2d(k, k, 3, padding=1))
        self.out = nn.Conv2d(k, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, cost: torch.Tensor, guidance: torch.Tensor) -> torch.Tensor:
        attn = torch.softmax(self.q(guidance) * self.key(cost) / (cost.shape[1] ** 0.5), dim=1)
        cross = attn * self.val(cost)
        conv = self.conv(cost) * self.conf(cost)
        return self.out(cross + self.beta * conv)


class GuidedCostMoE(nn.Module):
    def __init__(self, token_dim: int, k: int, hidden: int = 64, experts: int = 3) -> None:
        super().__init__()
        self.guidance = GuidanceMoE(token_dim * 2, hidden=hidden, experts=experts)
        self.router = nn.Conv2d(hidden + k, experts, 1)
        self.experts = nn.ModuleList([CostExpert(k, hidden) for _ in range(experts)])

    def forward(self, query_tokens: torch.Tensor, semantic_tokens: torch.Tensor, cost: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fused, sparse_weights = self.guidance(torch.cat([query_tokens, semantic_tokens], dim=1))
        weights = torch.softmax(self.router(torch.cat([cost, fused], dim=1)), dim=1)
        maps = torch.stack([expert(cost, fused) for expert in self.experts], dim=1)
        residual = (maps * weights.unsqueeze(2)).sum(dim=1)
        base = cost.min(dim=1, keepdim=True).values
        flat = base.flatten(1)
        lo = flat.min(dim=1).values[:, None, None, None]
        hi = flat.max(dim=1).values[:, None, None, None]
        base = (base - lo) / (hi - lo + 1e-6)
        base_logit = torch.logit(base.clamp(1e-4, 1.0 - 1e-4))
        return base_logit + residual, sparse_weights

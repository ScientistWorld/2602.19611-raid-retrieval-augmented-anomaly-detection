"""RAID (Cai et al., CVPR 2026): hierarchical vector database, hierarchical
retrieval -> anomaly cost volume, and the guided Mixture-of-Experts filter.

The filter follows the paper (Sec. 3.4, Appendix S1) and the official code
(`method/RAID/RAID/src/moe1.py`, `src/expert.py`):

* stage 1 (MoE_g): a convolutional router over cat(query tokens, semantic
  prototype) picks the top-2 of 3 guidance experts (sparse routing); each
  expert is a 3x3 conv block with a skip connection that concatenates its
  input -> fused guidance g~ (768 + 384 channels);
* stage 2 (MoE_C): a router over cat(g~, C) softly weights 3 denoising
  experts; each expert runs a cross-attention branch (query from g~, key/value
  from the cost volume C) modulated by a convolutional confidence gate
  (beta = 0.1), and a conv head + sigmoid gives that expert's anomaly map;
* the final map adds the filtered map to the raw matching cost (min over the
  K retrieved instances), as in the official inference code.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Hierarchical vector database and retrieval (paper Sec. 3.2-3.3)
# --------------------------------------------------------------------------

def spherical_kmeans(x: torch.Tensor, k: int, iters: int = 30, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine k-means on L2-normalised rows. Returns (centroids [k, D], labels [N])."""
    x = F.normalize(x, dim=-1)
    k = min(k, x.shape[0])
    g = torch.Generator(device="cpu").manual_seed(seed)
    centroids = x[torch.randperm(x.shape[0], generator=g)[:k].to(x.device)].clone()
    labels = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
    for _ in range(iters):
        labels = (x @ centroids.T).argmax(dim=1)
        sums = torch.zeros_like(centroids).index_add_(0, labels, x)
        counts = torch.bincount(labels, minlength=k)
        empty = counts == 0
        if empty.any():  # re-seed empty clusters with random points
            sums[empty] = x[torch.randperm(x.shape[0], generator=g)[: int(empty.sum())].to(x.device)]
        centroids = F.normalize(sums, dim=-1)
    labels = (x @ centroids.T).argmax(dim=1)
    return centroids, labels


@dataclass
class HierarchicalIndex:
    class_names: list[str]
    class_protos: torch.Tensor          # [C, D] class prototypes (from CLS tokens)
    sem_protos: list[torch.Tensor]      # per class [S, D] semantic prototypes
    bank: list[torch.Tensor]            # per class [T, D] instance tokens
    bank_sem: list[torch.Tensor]        # per class [T] semantic-prototype id of each instance
    bank_img: list[torch.Tensor]        # per class [T] global template-image index of each instance


def build_index(cls_tokens: torch.Tensor, patch_tokens: torch.Tensor, class_ids: torch.Tensor,
                class_names: list[str], image_index: torch.Tensor, n_semantic: int = 50,
                seed: int = 0) -> HierarchicalIndex:
    """cls_tokens [N, D], patch_tokens [N, P, D] of the templates; class_ids [N]."""
    cls_n = F.normalize(cls_tokens, dim=-1)
    patch_n = F.normalize(patch_tokens, dim=-1)
    protos, sems, banks, bsem, bimg = [], [], [], [], []
    for c in range(len(class_names)):
        sel = (class_ids == c).nonzero(as_tuple=True)[0]
        # class prototype = 1-means of the class's CLS tokens (official code: k=1 per class)
        protos.append(F.normalize(cls_n[sel].mean(dim=0), dim=-1))
        tokens = patch_n[sel].reshape(-1, patch_n.shape[-1])
        centroids, labels = spherical_kmeans(tokens, n_semantic, seed=seed + c)
        sems.append(centroids)
        banks.append(tokens.contiguous())
        bsem.append(labels)
        bimg.append(image_index[sel].repeat_interleave(patch_n.shape[1]))
    return HierarchicalIndex(class_names, torch.stack(protos), sems, banks, bsem, bimg)


def predict_class(index: HierarchicalIndex, cls_tokens: torch.Tensor) -> torch.Tensor:
    """Top level of the hierarchy: nearest class prototype by cosine similarity."""
    return (F.normalize(cls_tokens, dim=-1) @ index.class_protos.T).argmax(dim=1)


def hierarchical_retrieval(index: HierarchicalIndex, class_idx: torch.Tensor, patches: torch.Tensor,
                           k_semantic: int = 5, k_instances: int = 150,
                           exclude_img: torch.Tensor | None = None,
                           chunk: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """Coarse-to-fine retrieval (paper Sec. 3.3).

    For every query patch token: inside its image's class, retrieve the top-K'
    semantic prototypes, search only the instance tokens indexed under those
    prototypes (an inverted-file search with nprobe = K'), keep the top-K
    instances, and build the cost volume C = 1 - cos. The most relevant
    semantic prototype is kept as guidance.

    patches: [B, P, D] (raw or normalised). Returns cost [B, K, P] sorted
    ascending, and semantic guidance [B, D, P].
    The similarities against non-probed lists are masked out before the top-K,
    so the retrieved set equals that of an IVF search restricted to the probed
    lists (the dense masked product is just a fast GPU implementation of it).
    """
    q_all = F.normalize(patches.float(), dim=-1)
    b, p, d = q_all.shape
    cost = q_all.new_empty(b, k_instances, p)
    guide = q_all.new_empty(b, d, p)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False  # exact fp32 similarities for retrieval
    try:
        for c in class_idx.unique().tolist():
            sel = (class_idx == c).nonzero(as_tuple=True)[0]
            q = q_all[sel].reshape(-1, d)
            sem = index.sem_protos[c]
            top_sem = (q @ sem.T).topk(min(k_semantic, sem.shape[0]), dim=1).indices
            probe = torch.zeros(q.shape[0], sem.shape[0], dtype=torch.bool, device=q.device)
            probe.scatter_(1, top_sem, True)
            g = sem[top_sem[:, 0]]
            bank, bsem, bimg = index.bank[c], index.bank_sem[c], index.bank_img[c]
            excl = None
            if exclude_img is not None:
                excl = exclude_img[sel].repeat_interleave(p)
            out = q.new_empty(q.shape[0], k_instances)
            for s in range(0, q.shape[0], chunk):
                sims = q[s:s + chunk] @ bank.T
                allowed = probe[s:s + chunk][:, bsem]
                if excl is not None:
                    allowed &= bimg[None, :] != excl[s:s + chunk, None]
                sims = sims.masked_fill(~allowed, float("-inf"))
                top = sims.topk(min(k_instances, sims.shape[1]), dim=1).values
                c_ = (1.0 - top).nan_to_num(posinf=2.0, neginf=2.0).clamp(max=2.0)
                if c_.shape[1] < k_instances:
                    c_ = F.pad(c_, (0, k_instances - c_.shape[1]), value=2.0)
                out[s:s + chunk] = c_
            cost[sel] = out.reshape(len(sel), p, k_instances).permute(0, 2, 1)
            guide[sel] = g.reshape(len(sel), p, d).permute(0, 2, 1)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return cost, guide


# --------------------------------------------------------------------------
# Guided MoE filter (paper Sec. 3.4 and Appendix S1; official moe1.py/expert.py)
# --------------------------------------------------------------------------

class Router(nn.Module):
    """Conv router (4x4, stride 4) + global mean; zero-initialised. During
    training a small uniform noise breaks symmetry (official code)."""

    def __init__(self, input_dim: int, out_dim: int, patch_size: int = 4, stride: int = 4) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(input_dim, out_dim, patch_size, stride)
        nn.init.zeros_(self.conv1.weight)
        nn.init.zeros_(self.conv1.bias)
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x).mean(dim=(2, 3))
        if self.training:
            x = x + 0.01 * torch.rand_like(x)
        return x


class GuidanceExpert(nn.Module):
    """E_g: 3x3 conv + BN + ReLU with a skip connection concatenating the input."""

    def __init__(self, input_dim: int, out_dim: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(input_dim, out_dim, 3, padding=1), nn.BatchNorm2d(out_dim), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, self.conv(x)], dim=1)


class DenoisingExpert(nn.Module):
    """E_C: cross-attention (query = fused guidance, key/value = cost volume)
    with a confidence gate from the cost volume, residual, and a conv head."""

    def __init__(self, guide_dim: int, k: int, num_groups: int = 5, gate_scale: float = 0.1) -> None:
        super().__init__()
        self.gate_scale = gate_scale
        self.proj_x1 = nn.Sequential(nn.Conv2d(guide_dim, k, 3, padding=1, bias=False), nn.GroupNorm(num_groups, k), nn.SiLU())
        self.proj_x2_id = nn.Sequential(nn.Conv2d(k, k, 1, bias=False), nn.GroupNorm(num_groups, k))
        self.q = nn.Linear(k, k, bias=False)
        self.k = nn.Linear(k, k, bias=False)
        self.v = nn.Linear(k, k, bias=False)
        self.gate = nn.Sequential(nn.Conv2d(k, k // 2, 3, padding=1, bias=False), nn.GroupNorm(num_groups, k // 2), nn.SiLU(),
                                  nn.Conv2d(k // 2, k, 1, bias=True))
        self.ln_x1 = nn.LayerNorm(k)
        self.ln_x2 = nn.LayerNorm(k)
        self.ln_out = nn.LayerNorm(k)
        self.head = nn.Sequential(nn.Conv2d(k, k, 3, padding=1, bias=False), nn.GroupNorm(num_groups, k), nn.SiLU(),
                                  nn.Conv2d(k, 1, 1, bias=True))
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, guide: torch.Tensor, cost: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, k, h, w = cost.shape
        x1s = self.ln_x1(self.proj_x1(guide).flatten(2).transpose(1, 2))
        x2s = self.ln_x2(cost.flatten(2).transpose(1, 2))
        q, key, v = self.q(x1s), self.k(x2s), self.v(x2s)
        g = torch.sigmoid(self.gate(cost)).flatten(2).transpose(1, 2)
        v = v * (1.0 + self.gate_scale * g)
        attn = torch.softmax((q @ key.transpose(-2, -1)) / (k ** 0.5), dim=-1)
        y = self.ln_out(attn @ v + self.proj_x2_id(cost).flatten(2).transpose(1, 2))
        logits = self.head(y.transpose(1, 2).reshape(b, k, h, w)).reshape(b, h * w)
        matching = cost.min(dim=1).values.reshape(b, h * w)
        return torch.sigmoid(logits), matching


class GuidedMoEFilter(nn.Module):
    """Two-stage guided MoE filter (official NonlinearMixtureRes)."""

    def __init__(self, token_dim: int = 384, k: int = 150, experts_g: int = 3, experts_c: int = 3) -> None:
        super().__init__()
        in_dim = 2 * token_dim                  # cat(query tokens, semantic prototype)
        fused = in_dim + token_dim              # expert output: cat(input, conv)
        self.router = Router(in_dim, experts_g)
        self.router2 = Router(fused + k, experts_c)
        self.models = nn.ModuleList([GuidanceExpert(in_dim, token_dim) for _ in range(experts_g)])
        self.models2 = nn.ModuleList([DenoisingExpert(fused, k) for _ in range(experts_c)])
        self.expert_num = experts_g
        self.expert_num2 = experts_c

    def forward(self, x: torch.Tensor, cost: torch.Tensor, dense_routing: bool = True):
        """x: [B, 2D, H, W] guidance input, cost: [B, K, H, W].
        Returns (filtered map [B, HW] in (0,1), balance loss, matching cost [B, HW])."""
        b = x.shape[0]
        select1 = F.softmax(self.router(x), dim=1)                       # [B, E_g]
        idx = select1.topk(2, dim=-1).indices
        hard = torch.zeros_like(select1).scatter_(1, idx, 1.0)
        mask = hard + (select1 - select1.detach())                        # sparse top-2, straight-through
        outs = torch.stack([self.models[i](x * mask[:, i].view(b, 1, 1, 1)) for i in range(self.expert_num)])
        fused = torch.einsum("be,ebchw->bchw", select1, outs)
        density_proxy = select1.mean(dim=0)
        density_actual = mask.mean(dim=0)
        loss = (density_proxy * density_actual).mean() * self.expert_num2
        loss = loss + 0.01 * (-(select1 * torch.log(select1 + 1e-9)).sum(dim=1).mean())

        if not dense_routing:  # official warm-up: plain average of the denoising experts
            res = [e(fused, cost) for e in self.models2]
            out = sum(r[0] for r in res) / len(res)
            matching = res[-1][1]
        else:
            select = F.softmax(self.router2(torch.cat([fused, cost], dim=1)), dim=1)
            select = select + 1e-2
            select = select / select.sum(dim=1, keepdim=True)
            importance = select.mean(dim=0)
            loss = loss + (importance * importance).sum() * select.shape[1]
            res = [e(fused, cost) for e in self.models2]
            out = torch.einsum("be,ebh->bh", select, torch.stack([r[0] for r in res]))
            matching = res[-1][1]
        return out, loss, matching


class BinaryFocalLoss(nn.Module):
    """Focal loss on probabilities (official src/loss.py: alpha=0.5, gamma=4)."""

    def __init__(self, alpha: float = 0.5, gamma: float = 4.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy(probs.clamp(1e-6, 1 - 1e-6), targets, reduction="none")
        pt = torch.exp(-bce)
        return (self.alpha * (1 - pt) ** self.gamma * bce).mean()

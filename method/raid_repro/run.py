"""Train RAID's guided MoE filter on all 15 MVTec AD categories (one unified
model, paper's multi-class full-shot setting) and predict every test image.

Pipeline (paper Sec. 3 + official code):
1. frozen DINOv2-S tokens of 80 templates per class -> hierarchical vector
   database (class prototypes, 50 semantic prototypes per class, instance tokens);
2. training: every normal training image, with on-the-fly synthetic anomalies,
   is retrieved against the database (K' = 5, K = 150) and the filter is
   trained with focal loss + 0.005 * routing-balance loss (Adam, lr 1e-4);
3. inference: class prototype -> semantic prototypes -> instances -> cost
   volume -> filter; anomaly map = filtered map + raw matching cost; image
   score = mean of the top 1% map cells.

Writes ``<output-dir>/predictions.jsonl`` (RAID) and, with ``--raw-output-dir``,
the hierarchical-retrieval-only map (no filter; the paper's Table 6 ID 0).
Resumable: a checkpoint is saved after every epoch.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.backbone import (DinoV2Backbone, GRID, IMAGE_SIZE, TOKEN_DIM, anomaly_maps_for_output,
                           load_images_u8, mean_top_fraction, write_predictions)
from data.mvtec import DEFAULT_ROOT, load_manifest, template_images
from method.raid_repro.model import (BinaryFocalLoss, GuidedMoEFilter, build_index,
                                     hierarchical_retrieval, predict_class)
from method.raid_repro.synth import synthesize


def _guidance_input(patches: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
    """cat(query tokens, retrieved semantic prototype) as a [B, 2D, 32, 32] map."""
    b = patches.shape[0]
    q = patches.transpose(1, 2).reshape(b, TOKEN_DIM, GRID, GRID)
    return torch.cat([q, guide.reshape(b, TOKEN_DIM, GRID, GRID)], dim=1)


def build_database(args, manifest, backbone, train_paths, device):
    templates = template_images(manifest, args.templates, args.template_seed)
    names = manifest["categories"]
    path_to_idx = {p: i for i, p in enumerate(train_paths)}
    t_paths = [p for c in names for p in templates[c]]
    t_cls = torch.tensor([names.index(c) for c in names for _ in templates[c]], device=device)
    t_idx = torch.tensor([path_to_idx[p] for p in t_paths], device=device)
    imgs = load_images_u8(args.dataset_root, t_paths)
    cls_l, pat_l = [], []
    for s in range(0, len(t_paths), args.batch_size):
        c, p = backbone(imgs[s:s + args.batch_size].to(device))
        cls_l.append(c)
        pat_l.append(p)
    index = build_index(torch.cat(cls_l), torch.cat(pat_l), t_cls, names, t_idx,
                        n_semantic=args.semantic_prototypes, seed=args.template_seed)
    print(f"database: {len(t_paths)} templates, {sum(b.shape[0] for b in index.bank)} instance tokens, "
          f"{args.semantic_prototypes} semantic prototypes/class", flush=True)
    return index


def train(args, manifest, backbone, index, device) -> GuidedMoEFilter:
    names = manifest["categories"]
    train_paths = [r["image"] for r in manifest["train"]]
    train_cls = [r["category"] for r in manifest["train"]]
    cls_ids = torch.tensor([names.index(c) for c in train_cls], device=device)
    imgs = load_images_u8(args.dataset_root, train_paths)  # uint8 [N, 3, 256, 256] on CPU
    imgs = imgs.to(device)
    img_ids = torch.arange(len(train_paths), device=device)

    model = GuidedMoEFilter(TOKEN_DIM, args.k_instances).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = BinaryFocalLoss()
    warmup = int(round(args.warmup_frac * args.epochs))
    ckpt_dir = args.checkpoint_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "last.pt"
    start_epoch = 0
    perm_gen = torch.Generator().manual_seed(args.seed)
    synth_gen = torch.Generator().manual_seed(args.seed + 1)
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch = ck["epoch"]
        perm_gen.set_state(ck["perm_gen"])
        synth_gen.set_state(ck["synth_gen"])
        torch.set_rng_state(ck["torch_rng"])
        if torch.cuda.is_available() and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"], device=device)
        print(f"resumed from epoch {start_epoch}", flush=True)

    n = len(train_paths)
    steps = math.ceil(n / args.batch_size)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        perm = torch.randperm(n, generator=perm_gen).to(device)
        t0, tot, tot_f = time.time(), 0.0, 0.0
        for step in range(steps):
            idx = perm[step * args.batch_size:(step + 1) * args.batch_size]
            batch_cats = [names[i] for i in cls_ids[idx].tolist()]
            images, masks = synthesize(imgs[idx].float(), batch_cats, synth_gen)
            with torch.no_grad():
                _, patches = backbone(images)
                exclude = img_ids[idx] if args.leave_self_out else None
                cost, guide = hierarchical_retrieval(index, cls_ids[idx], patches, args.k_semantic,
                                                     args.k_instances, exclude_img=exclude)
            b = images.shape[0]
            x = _guidance_input(patches, guide)
            out, bal, _ = model(x, cost.reshape(b, args.k_instances, GRID, GRID), dense_routing=epoch >= warmup)
            out = F.interpolate(out.reshape(b, 1, GRID, GRID), size=(IMAGE_SIZE, IMAGE_SIZE),
                                mode="bilinear", align_corners=True)
            focal = criterion(out, masks)
            loss = focal + args.lambda_bal * bal
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            tot_f += float(focal.detach())
            if epoch == start_epoch and step == 9:
                print(f"  first 10 steps: {(time.time() - t0) / 10:.3f} s/step", flush=True)
        dt = time.time() - t0
        print(f"epoch {epoch + 1}/{args.epochs} loss={tot / steps:.5f} focal={tot_f / steps:.5f} "
              f"routing={'dense' if epoch >= warmup else 'avg'} {dt:.0f}s", flush=True)
        state = {
            "model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1,
            "perm_gen": perm_gen.get_state(), "synth_gen": synth_gen.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if torch.cuda.is_available() else None,
            "config": {k: str(v) for k, v in vars(args).items()},
        }
        torch.save(state, ckpt_dir / "last.tmp")
        (ckpt_dir / "last.tmp").replace(ckpt_path)
    del imgs
    return model


@torch.no_grad()
def predict(args, manifest, backbone, index, model, device) -> None:
    model.eval()
    warmup = int(round(args.warmup_frac * args.epochs))
    dense = args.epochs > warmup
    ids = [r["id"] for r in manifest["test"]]
    imgs = load_images_u8(args.dataset_root, [r["image"] for r in manifest["test"]])
    outs = {"raid": args.output_dir / "predictions.jsonl"}
    if args.raw_output_dir:
        outs["raw"] = args.raw_output_dir / "predictions.jsonl"
    for p in outs.values():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.unlink(missing_ok=True)
    class_hist = {}
    for s in range(0, len(ids), args.batch_size):
        cls_tok, patches = backbone(imgs[s:s + args.batch_size].to(device))
        b = patches.shape[0]
        cls_idx = predict_class(index, cls_tok)
        for c in cls_idx.tolist():
            class_hist[index.class_names[c]] = class_hist.get(index.class_names[c], 0) + 1
        cost, guide = hierarchical_retrieval(index, cls_idx, patches, args.k_semantic, args.k_instances)
        out, _, matching = model(_guidance_input(patches, guide), cost.reshape(b, args.k_instances, GRID, GRID),
                                 dense_routing=dense)
        final = (out + matching).reshape(b, GRID, GRID)
        raw = matching.reshape(b, GRID, GRID)
        bid = ids[s:s + args.batch_size]
        write_predictions(outs["raid"], bid, mean_top_fraction(final).cpu().numpy(),
                          anomaly_maps_for_output(final, args.out_res).cpu().numpy())
        if "raw" in outs:
            write_predictions(outs["raw"], bid, mean_top_fraction(raw).cpu().numpy(),
                              anomaly_maps_for_output(raw, args.out_res).cpu().numpy())
    print(f"predicted classes of test images: {json.dumps(class_hist)}", flush=True)
    print(f"wrote {', '.join(str(p) for p in outs.values())}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/raid_repro"))
    parser.add_argument("--raw-output-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/raid_repro"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--templates", type=int, default=80)
    parser.add_argument("--template-seed", type=int, default=0)
    parser.add_argument("--semantic-prototypes", type=int, default=50)
    parser.add_argument("--k-semantic", type=int, default=5)
    parser.add_argument("--k-instances", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--warmup-frac", type=float, default=0.3,
                        help="fraction of epochs with averaged denoising experts before dense routing (official: 30/100)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lambda-bal", type=float, default=0.005)
    parser.add_argument("--leave-self-out", action="store_true",
                        help="exclude a training image's own tokens from its retrieval")
    parser.add_argument("--out-res", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    manifest = load_manifest(args.dataset_root)
    backbone = DinoV2Backbone().to(device)
    train_paths = [r["image"] for r in manifest["train"]]
    index = build_database(args, manifest, backbone, train_paths, device)
    if args.predict_only:
        model = GuidedMoEFilter(TOKEN_DIM, args.k_instances).to(device)
        model.load_state_dict(torch.load(args.checkpoint_dir / "last.pt", map_location=device,
                                         weights_only=False)["model"])
    else:
        model = train(args, manifest, backbone, index, device)
    predict(args, manifest, backbone, index, model, device)


if __name__ == "__main__":
    main()

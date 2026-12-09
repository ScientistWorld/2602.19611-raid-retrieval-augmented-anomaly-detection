"""Flat nearest-neighbour retrieval baseline (PatchCore / AnomalyDINO style).

One flat memory bank holding every patch token of the normal templates of all
15 categories ("Flat, Multi" database). Each test patch's anomaly score is its
cosine distance to the single nearest bank token; the image score is the mean
of the top 1% patch scores. No learned component.

``--templates 0`` puts every normal training image (all 3629) into the bank:
the exhaustive search a hierarchical index exists to avoid.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from data.backbone import (DinoV2Backbone, anomaly_maps_for_output, load_images_u8,
                           mean_top_fraction, write_predictions, GRID)
from data.mvtec import DEFAULT_ROOT, load_manifest, template_images, train_by_category


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/flat_knn"))
    parser.add_argument("--templates", type=int, default=80, help="templates per category; 0 = all normal images")
    parser.add_argument("--template-seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bank-chunk", type=int, default=65536)
    parser.add_argument("--out-res", type=int, default=64)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    manifest = load_manifest(args.dataset_root)
    if args.templates > 0:
        per_cat = template_images(manifest, args.templates, args.template_seed)
    else:
        per_cat = train_by_category(manifest)
    bank_paths = [p for c in manifest["categories"] for p in per_cat[c]]
    print(f"flat bank: {len(bank_paths)} images x {GRID * GRID} tokens", flush=True)

    backbone = DinoV2Backbone().to(device)
    bank_imgs = load_images_u8(args.dataset_root, bank_paths)
    chunks = []
    for s in range(0, len(bank_paths), args.batch_size):
        _, p = backbone(bank_imgs[s:s + args.batch_size].to(device))
        chunks.append(F.normalize(p, dim=-1).reshape(-1, p.shape[-1]).half())
    bank = torch.cat(chunks)
    del chunks, bank_imgs

    test_ids = [r["id"] for r in manifest["test"]]
    test_imgs = load_images_u8(args.dataset_root, [r["image"] for r in manifest["test"]])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / "predictions.jsonl"
    out.unlink(missing_ok=True)
    for s in range(0, len(test_ids), args.batch_size):
        _, p = backbone(test_imgs[s:s + args.batch_size].to(device))
        q = F.normalize(p, dim=-1)
        b, n, d = q.shape
        qf = q.reshape(-1, d).half()
        best = torch.full((qf.shape[0],), -2.0, device=device)
        for qs in range(0, qf.shape[0], 4096):
            for c in range(0, bank.shape[0], args.bank_chunk):
                sims = (qf[qs:qs + 4096] @ bank[c:c + args.bank_chunk].T).max(dim=1).values.float()
                best[qs:qs + 4096] = torch.maximum(best[qs:qs + 4096], sims)
        dist = (1.0 - best).reshape(b, GRID, GRID)
        scores = mean_top_fraction(dist)
        maps = anomaly_maps_for_output(dist, args.out_res)
        write_predictions(out, test_ids[s:s + args.batch_size], scores.cpu().numpy(), maps.cpu().numpy())
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()

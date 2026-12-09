# Overview

Paper: *RAID: Retrieval-Augmented Anomaly Detection* (arXiv 2602.19611, CVPR 2026).

The paper treats unsupervised anomaly detection as a retrieval problem.
Normal patch features are stored in a database. Each test patch retrieves
normal evidence from it, and a learned filter turns the noisy match costs
into an anomaly map. The paper reports state-of-the-art full-shot,
multi-class results on MVTec AD (Table 1: 99.4 I-AUROC, 98.6 P-AUROC,
71.7 P-AP).

The gym covers that setting:

- one unified model over all 15 MVTec AD categories, trained on normal
  images only;
- the frozen DINOv2 ViT-S/14 backbone;
- an independent evaluator over two disjoint halves of the MVTec test set.

Shipped submissions in `outputs/`:

| Submission | Role |
|---|---|
| `raid_repro` | Paper reproduction (reference) |
| `raid_no_filter` | Retrieval-only ablation |
| `flat_knn` | Flat nearest-neighbour baseline on the same features and templates |

See `problem.md` and `evaluation.md` for the contract, `method.md` for the
reference method, and `scoring/` for targets and constraints.

# Targets

One experiment, `mvtec_ad_multiclass` (weight 1.0), scored on the hidden slice
(`scoring/scores_test.json`) against the reference `raid_repro`.

| Metric | Coefficient | Role |
|---|---|---|
| `pixel_ap` (primary) | 1.0 | Benefit: localization of rare defect pixels (paper's largest gain) |
| `pixel_f1max` | 0.6 | Benefit: best-threshold segmentation |
| `pixel_aupro` | 0.6 | Benefit: per-region localization (small defects count) |
| `pixel_auroc` | 0.5 | Benefit: pixel ranking (paper headline) |
| `image_auroc` | 0.25 | Benefit: image detection (paper headline; near ceiling, noisy) |
| `image_ap` | 0.1 | Benefit: image detection under class imbalance (near ceiling) |
| `image_f1max` | 0.1 | Benefit: best-threshold image decision (near ceiling) |

The image-level metrics carry small weights. Most categories are already at
100 there, and seed-to-seed noise is as large as the differences between
methods. A gain there needs to hold across seeds before it means anything.

Constraint side:

- The evaluator enforces the output contract on every run. A broken contract
  scores 0 in every metric.
- The problem rules in `scoring/CONSTRAINTS.md` must hold:
  - normal-only training;
  - no eval labels;
  - at most 80 templates per category in any test-time memory;
  - frozen DINOv2-S as the only pretrained network;
  - one unified model;
  - inductive scoring.
- The paper's claim is a gain over flat nearest-neighbour matching *at the
  same memory budget and backbone*. A score bought by breaking these rules
  does not count.

Every metric above is written by both evaluators for every method under
`outputs/`. Paper values are in `scoring/reference.json`.

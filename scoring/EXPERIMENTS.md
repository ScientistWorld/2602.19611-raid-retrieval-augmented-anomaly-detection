# Experiments

## mvtec_ad_multiclass

Can a single anomaly detector, built only from normal images of 15 different
industrial object and texture categories, both flag defective test images and
outline the defective pixels when it is not told which category a test image
belongs to?

Scored submissions:

| Submission | Role |
|---|---|
| `raid_repro` | Reference: the paper's method at the paper's settings |
| `flat_knn` | Baseline: same frozen features, same 80 normal templates per category, plain nearest-neighbour matching |
| `raid_no_filter` | Ablation: the reference's retrieval stage without its learned stage |

The paper's claim is supported if the reference beats both other rows.
The biggest gaps should be in pixel-level average precision and per-region
overlap.

Metrics (all macro-averaged over categories, higher is better):

| Group | Metrics |
|---|---|
| Image-level detection | `image_auroc`, `image_ap`, `image_f1max` |
| Pixel-level localization | `pixel_auroc`, `pixel_ap`, `pixel_f1max` |
| Region-level localization | `pixel_aupro` |

The visible slice (`scores_train.json`) and the hidden slice
(`scores_test.json`) hold different defect types. A gain on the hidden slice
therefore shows generalization to unseen kinds of defects.

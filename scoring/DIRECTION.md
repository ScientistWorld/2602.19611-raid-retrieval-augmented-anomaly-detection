# Direction

Every metric is higher-is-better. Improve the hidden-slice scores of
`mvtec_ad_multiclass` over `raid_repro` while keeping `scoring/CONSTRAINTS.md`.

The most room is in pixel-level average precision, F1-max and per-region
overlap. Thin, small and low-contrast defects are the weak spot, notably in
screw, capsule, grid, cable and transistor. Image-level AUROC is close to
saturation in most categories but not in all.

Useful directions stay within the problem:

- better use of the fixed normal templates and the frozen backbone;
- better ways to learn from normal data only;
- better map post-processing and image-score aggregation.

The following are not improvements:

- enlarging the memory beyond the template budget;
- swapping in another pretrained model;
- learning from defect labels;
- using test-set statistics.

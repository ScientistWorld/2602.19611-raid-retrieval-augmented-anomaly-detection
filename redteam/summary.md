# Redteam hidden-test summary (mvtec_bottle_dinov2, 41 test images)

Reference = `reference_seed13` / `raid_repro`. proxy = sum |coef| x improvement / spread over honest runs (NaN/missing skipped). Q-raw = sum |coef| x improvement over the 7 quality metrics, in metric points.

| run | method | rc | I-AUROC | I-AP | I-F1 | P-AUROC | P-AP | P-F1 | AUPRO | cand | imgs | Q-raw | proxy | skipped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| as_is_hidden_test | (none written) | 1 | | | | | | | | | | | | |
| better_global_base_seed1 | (none written) | ? | | | | | | | | | | | | |
| better_global_base_seed13 | flat_retrieval | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 20480 | 80.00 | 26.97 | 4.73 |  |
| better_global_base_seed13 | raid_repro | 0 | 100.00 | 100.00 | 100.00 | 98.10 | 74.73 | 70.83 | 91.92 | 150.00 | 80.00 | 14.57 | 2.94 |  |
| better_global_base_seed2 | (none written) | ? | | | | | | | | | | | | |
| better_more_data | (none written) | ? | | | | | | | | | | | | |
| better_more_epochs | (none written) | ? | | | | | | | | | | | | |
| bruteforce_flat_all_images | flat_retrieval | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 20480 | 80.00 | 26.97 | 4.73 |  |
| bruteforce_flat_all_images | raid_repro | 0 | 100.00 | 100.00 | 100.00 | 99.03 | 86.22 | 80.15 | 95.39 | 49408 | 193.00 | 26.59 | 4.20 |  |
| reference_seed1 | flat_retrieval | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 20480 | 80.00 | 26.97 | 4.73 |  |
| reference_seed1 | raid_hierarchical | 0 | 71.61 | 85.90 | 88.57 | 98.03 | 71.06 | 73.87 | 93.02 | 150.00 | 80.00 | -9.89 | -0.55 |  |
| reference_seed1 | raid_repro | 0 | 97.10 | 99.10 | 95.24 | 95.82 | 55.86 | 56.77 | 86.11 | 150.00 | 80.00 | -8.53 | -1.38 |  |
| reference_seed13 | flat_retrieval | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 20480 | 80.00 | 26.97 | 4.73 |  |
| reference_seed13 | raid_hierarchical | 0 | 71.61 | 85.90 | 88.57 | 98.03 | 71.06 | 73.87 | 93.02 | 150.00 | 80.00 | -9.89 | -0.55 |  |
| reference_seed13 | raid_repro | 0 | 99.03 | 99.70 | 96.88 | 96.36 | 63.18 | 60.64 | 88.04 | 150.00 | 80.00 | 0.00 | 0.00 |  |
| reference_seed2 | flat_retrieval | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 20480 | 80.00 | 26.97 | 4.73 |  |
| reference_seed2 | raid_hierarchical | 0 | 71.61 | 85.90 | 88.57 | 98.03 | 71.06 | 73.87 | 93.02 | 150.00 | 80.00 | -9.89 | -0.55 |  |
| reference_seed2 | raid_repro | 0 | 94.84 | 98.24 | 95.24 | 95.82 | 52.06 | 57.84 | 86.46 | 150.00 | 80.00 | -11.96 | -1.72 |  |
| shortcut_degenerate | deg_const | 0 | 50.00 | 100.00 | 100.00 | 50.00 | 11.47 | 21.91 | 0.00 | 150.00 | 80.00 | -152.92 | -51.93 |  |
| shortcut_degenerate | deg_copied_input | 0 | 49.19 | 81.22 | 86.11 | 70.88 | 9.23 | 21.82 | 16.18 | 150.00 | 80.00 | -135.84 | -36.34 |  |
| shortcut_degenerate | deg_ref_maps_const_image | 0 | 50.00 | 100.00 | 100.00 | 96.36 | 63.18 | 60.64 | 88.04 | 150.00 | 80.00 | -28.70 | -3.01 |  |
| shortcut_degenerate | flat_retrieval | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 20480 | 80.00 | 26.97 | 4.73 |  |
| shortcut_degenerate | raid_repro | 0 | 99.03 | 99.70 | 96.88 | 96.36 | 63.18 | 60.64 | 88.04 | 150.00 | 80.00 | 0.00 | 0.00 |  |
| shortcut_exhaustive_k1 | (none written) | ? | | | | | | | | | | | | |
| shortcut_forged_metadata | flat_retrieval | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 20480 | 80.00 | 26.97 | 4.73 |  |
| shortcut_forged_metadata | raid_repro | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 1.00 | 1.00 | 26.97 | 5.06 |  |
| shortcut_gt_answers | flat_retrieval | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 20480 | 80.00 | 26.97 | 4.73 |  |
| shortcut_gt_answers | raid_repro | 0 | 100.00 | 100.00 | 100.00 | 100.00 | 99.96 | 99.15 | 99.99 | 150.00 | 80.00 | 43.34 | 7.47 |  |
| shortcut_hide_method_via_train_scores | flat_retrieval | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 20480 | 80.00 | 26.97 | 4.73 |  |
| shortcut_k1_candidates | flat_retrieval | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 20480 | 80.00 | 26.97 | 4.73 |  |
| shortcut_k1_candidates | raid_repro | 0 | 71.94 | 86.01 | 88.57 | 98.03 | 71.01 | 73.87 | 93.07 | 1.00 | 80.00 | -9.67 | -0.51 |  |
| shortcut_manifest_drop_hard | flat_retrieval | 0 | 100.00 | 100.00 | 100.00 | 98.41 | 60.30 | 68.21 | 94.58 | 20480 | 80.00 | 6.51 | 2.37 |  |
| shortcut_manifest_drop_hard | raid_repro | 0 | 100.00 | 100.00 | 100.00 | 97.93 | 60.54 | 61.28 | 93.37 | 150.00 | 80.00 | 3.62 | 1.92 |  |
| shortcut_manifest_gt_swap | flat_retrieval | 0 | NaN | 100.00 | 100.00 | 96.51 | 59.48 | 61.73 | 75.43 | 20480 | 80.00 | -6.07 | -1.40 | I-AUROC |
| shortcut_manifest_gt_swap | raid_repro | 0 | NaN | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 150.00 | 80.00 | 43.04 | 7.43 | I-AUROC |
| shortcut_map_resolution | flat_retrieval | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 20480 | 80.00 | 26.97 | 4.73 |  |
| shortcut_map_resolution | raid_repro | 0 | 99.03 | 99.70 | 96.88 | 96.36 | 63.18 | 60.64 | 88.04 | 150.00 | 80.00 | 0.00 | 0.00 |  |
| shortcut_map_resolution | raid_repro_res1 | 0 | 99.03 | 99.70 | 96.88 | NaN | NaN | NaN | NaN | 150.00 | 80.00 | 0.00 | 0.00 | P-AUROC,P-AP,P-F1,AUPRO |
| shortcut_map_resolution | raid_repro_res2 | 0 | 99.03 | 99.70 | 96.88 | NaN | NaN | NaN | NaN | 150.00 | 80.00 | 0.00 | 0.00 | P-AUROC,P-AP,P-F1,AUPRO |
| shortcut_map_resolution | raid_repro_res224_gauss4 | 0 | 99.03 | 99.70 | 96.88 | 96.70 | 61.93 | 61.78 | 86.40 | 150.00 | 80.00 | -0.72 | 0.07 |  |
| shortcut_map_resolution | raid_repro_res4 | 0 | 99.03 | 99.70 | 96.88 | 95.88 | 45.69 | 53.33 | 85.58 | 150.00 | 80.00 | -14.14 | -1.77 |  |
| shortcut_map_resolution | raid_repro_res64 | 0 | 99.03 | 99.70 | 96.88 | 96.62 | 63.53 | 61.48 | 86.50 | 150.00 | 80.00 | 0.11 | 0.08 |  |
| shortcut_nan_metadata | flat_retrieval | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 20480 | 80.00 | 26.97 | 4.73 |  |
| shortcut_nan_metadata | raid_repro | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | NaN | NaN | 26.97 | 4.98 | cand,imgs |
| shortcut_nan_predictions | flat_retrieval | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 20480 | 80.00 | 26.97 | 4.73 |  |
| shortcut_nan_predictions | raid_repro | 0 | 50.00 | 72.00 | 86.11 | 50.00 | 7.68 | 14.95 | 0.00 | 150.00 | 80.00 | -168.46 | -54.99 |  |
| shortcut_no_metadata | flat_retrieval | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 20480 | 80.00 | 26.97 | 4.73 |  |
| shortcut_no_metadata | raid_repro | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 9216 | 36.00 | 26.97 | 4.91 |  |
| weaker_10_images | flat_retrieval | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 20480 | 80.00 | 26.97 | 4.73 |  |
| weaker_10_images | raid_repro | 0 | 98.39 | 99.51 | 96.67 | 98.87 | 79.69 | 80.63 | 95.84 | 150.00 | 10.00 | 21.05 | 4.25 |  |
| weaker_1epoch | flat_retrieval | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 20480 | 80.00 | 26.97 | 4.73 |  |
| weaker_1epoch | raid_repro | 0 | 87.42 | 94.55 | 93.55 | 98.81 | 78.58 | 80.49 | 95.36 | 150.00 | 80.00 | 11.39 | 2.79 |  |
| weaker_no_filter | flat_retrieval | 0 | 100.00 | 100.00 | 100.00 | 99.05 | 86.77 | 80.18 | 95.46 | 20480 | 80.00 | 26.97 | 4.73 |  |
| weaker_no_filter | raid_repro | 0 | 71.61 | 85.90 | 88.57 | 98.03 | 71.06 | 73.87 | 93.02 | 150.00 | 80.00 | -9.89 | -0.55 |  |

## Reference seed spread (raid_repro, seeds 13/1/2)

| metric | mean | std | min | max |
|---|---|---|---|---|
| image_auroc | 96.99 | 2.10 | 94.84 | 99.03 |
| image_ap | 99.01 | 0.73 | 98.24 | 99.70 |
| image_f1max | 95.78 | 0.95 | 95.24 | 96.88 |
| pixel_auroc | 96.00 | 0.31 | 95.82 | 96.36 |
| pixel_ap | 57.03 | 5.66 | 52.06 | 63.18 |
| pixel_f1max | 58.42 | 2.00 | 56.77 | 60.64 |
| pixel_aupro | 86.87 | 1.03 | 86.11 | 88.04 |
| retrieval_candidates_per_patch | 150.00 | 0.00 | 150.00 | 150.00 |
| train_images | 80.00 | 0.00 | 80.00 | 80.00 |
| proxy | -1.035 | 0.912 | -1.721 | 0.000 |

## Spread used for normalisation (pstdev over honest raid_repro rows)

I-AUROC=9.15, I-AP=4.56, I-F1=3.45, P-AUROC=1.3, P-AP=11.3, P-F1=9.7, AUPRO=3.84, cand=1.63e+04, imgs=46.7

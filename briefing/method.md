# Method

RAID, Retrieval-Augmented Anomaly Detection, uses a frozen vision backbone to extract image-level and patch-level tokens from normal images. Normal features form a hierarchical vector database: class prototypes summarize image tokens, semantic prototypes cluster normal patch tokens, and instance tokens are stored under their semantic prototype.

For a query image, RAID retrieves the likely class prototype, then retrieves candidate semantic prototypes for each patch, searches only the corresponding instance-token groups, and constructs a patchwise cost volume from cosine distances. A guided mixture-of-experts filter processes this cost volume in two stages. First, sparse-routed experts fuse query patch tokens with retrieved semantic guidance. Second, dense-routed cost-volume experts combine a cross-attention branch and a confidence-aware convolution branch to produce the anomaly map. The image score is the mean of the highest scoring map cells.

This workspace includes the official RAID repository in `method/RAID` for reference and a compact runnable reproduction in `method/raid_repro`. The compact version preserves RAID's computation graph at reduced scale for a scheduler smoke job.

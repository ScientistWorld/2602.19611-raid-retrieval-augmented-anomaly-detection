# Overview

The paper proposes RAID, a retrieval-augmented anomaly detector for industrial visual inspection. RAID builds a hierarchical memory of normal patch features and uses retrieved semantic/instance evidence to guide a mixture-of-experts cost filter.

The current environment packages a smoke-scale reproduction with a deterministic anomaly dataset, flat retrieval baseline, RAID implementation, independent evaluator, and scheduler entry points. The next iteration should replace the synthetic smoke data with a verified MVTec or VisA download once a public URL is confirmed.

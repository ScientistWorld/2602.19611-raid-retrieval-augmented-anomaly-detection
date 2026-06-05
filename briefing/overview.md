# Overview

The paper proposes RAID, a retrieval-augmented anomaly detector for industrial visual inspection. RAID builds a hierarchical memory of normal patch features and uses retrieved semantic/instance evidence to guide a mixture-of-experts cost filter.

The current environment packages a reduced MVTec bottle reproduction with local DINOv2-small features, a flat retrieval baseline, a RAID implementation, independent evaluator, and scheduler entry points. A synthetic texture benchmark is retained only as a smoke/debug setting.

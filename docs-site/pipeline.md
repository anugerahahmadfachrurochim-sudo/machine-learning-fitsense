---
layout: default
title: ML training and inference pipeline
---
# ML training and inference pipeline

## Training

```mermaid
flowchart TD
  Data[Generate synthetic or prepare authorized labeled data] --> Validate[Validate schema, units and ranges]
  Validate --> Good{Valid?}
  Good -->|No| Stop[Stop and report errors]
  Good -->|Yes| Split[Split data and fit feature pipeline]
  Split --> Fit[Train per-target estimators]
  Fit --> Eval[Evaluate holdout metrics]
  Eval --> Save[Write artifacts, metadata and reports]
  Save --> Gate[Compatibility/readiness gate]
```

Typical commands from `ml/`: `python generate_dataset.py --rows 20000 --output data/activity_health_dataset.csv`, `python train.py --input data/activity_health_dataset.csv --output models`, `python cluster.py --input data/activity_health_dataset.csv --output models`.

## Runtime inference

API validates observation fields, assesses quality and runs deterministic fitness/screening logic. Only a compatible registry can add model predictions. Results preserve missing-field evidence and safety statements. `/analyze` can return rules plus a models section; `/predict` requires a ready registry; `/motion/predict` is the separate motion-window fallback contract.

Bootstrap dataset labels are not professionally validated health labels. Review model metadata and model card before using an artifact.

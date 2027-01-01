---
layout: default
title: ML diagrams
---
# ML diagrams

This page contains the high-level data lifecycle; architecture and pipeline pages describe component and training boundaries.

```mermaid
flowchart TD
  Dataset[Generated or authorized labeled data] --> Validate[Validate schema and ranges]
  Validate --> Split[Split train and holdout]
  Split --> Train[Fit estimators]
  Train --> Evaluate[Evaluate and document limitations]
  Evaluate --> Artifact[Write model and metadata]
  Artifact --> Gate[Compatibility gate]
  Request[Runtime request] --> Gate
  Gate --> Result[Return model/rule result with evidence]
```

Runtime ML does not own the FitSense application database. It consumes request data from the backend and reads model artifacts from its configured model directory.

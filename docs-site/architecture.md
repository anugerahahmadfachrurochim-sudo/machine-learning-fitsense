---
layout: default
title: ML architecture
---
# ML architecture

```mermaid
flowchart TD
  Request[Backend request] --> Route[FastAPI route]
  Route --> Schema[Observation parser and range validation]
  Schema --> Quality[Source, timestamp and completeness assessment]
  Quality --> Domain[Fitness rules and health screening]
  Quality --> Registry[Compatible model registry]
  Registry --> Predict[Appropriate estimator]
  Domain --> Result[Stable result envelope]
  Predict --> Result
  Result --> Locale[ID/EN labels, evidence and safety text]
  Locale --> Backend[Spring Boot adapter]
```

`src/api/` handles HTTP boundaries. `src/domain/` handles rules and screening. `src/data/` handles schema, feature construction and quality. `src/ml/` trains/evaluates/loads models. `src/services/` orchestrates responses. `src/localization.py` maps machine keys to Indonesian and English display text.

The response distinguishes deterministic screening from optional model predictions. Registry incompatibility must be visible and cannot be treated as a successful model prediction. See the [pipeline](pipeline.md), [API contract](api-contract.md) and [diagram](diagrams.md) pages.

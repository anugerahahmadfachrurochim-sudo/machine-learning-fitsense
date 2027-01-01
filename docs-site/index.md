---
layout: default
title: FitSense ML
---

# FitSense Activity and Health ML

The ML service validates observations, runs deterministic fitness/health rules, and adds compatible model predictions when artifacts pass the runtime gate. **Bahasa Indonesia:** layanan memvalidasi observasi, menjalankan aturan kebugaran/kesehatan, dan menambahkan prediksi model yang kompatibel. Output bersifat edukasional, bukan diagnosis.

```mermaid
flowchart LR
  Backend[Spring Boot] --> API[FastAPI routes]
  API --> Parse[Schema validation]
  Parse --> Quality[Data quality]
  Quality --> Rules[Fitness and screening rules]
  Quality --> Registry[Artifact compatibility gate]
  Registry --> Models[Model predictions]
  Rules --> Envelope[Localized response with evidence]
  Models --> Envelope
```

## Guides

- [Architecture](architecture.md)
- [Pipeline and inference](pipeline.md)
- [API contract and routes](api-contract.md)
- [Bilingual data dictionary](data-dictionary.md)
- [Use case/class/activity/data diagrams](diagrams.md)
- [Dataset handling and safety](data-and-safety.md)

## Run locally

From `ml/`, install `requirements.txt`, then run `python -m src.api.main`. The API listens on port `8082`. Check `/health` and `/models`; `/health` confirms process liveness, while `/models` reports whether artifacts are compatible. Configure `FITSENSE_ML_API_KEY` through a secret mechanism when protecting analysis/prediction routes.

## Model and data boundaries

Bootstrap data is synthetic and labels can be rule-derived. Model confidence is not medical certainty. Keep the actual source, missing-field evidence, data quality, model/rule version and bilingual disclaimer with results. Do not commit authorized personal health exports to this repository.

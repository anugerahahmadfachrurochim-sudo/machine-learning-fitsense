# FitSense ML service architecture

## Runtime layers

```mermaid
flowchart LR
  Backend[Spring Boot adapter] --> API[FastAPI routes]
  API --> Contract[Schema and request contract]
  Contract --> Domain[Validation, quality, rules]
  Domain --> Facade[Analysis and prediction services]
  Facade --> Registry[Versioned model registry]
  Registry --> Artifacts[(joblib artifacts and metadata)]
  Facade --> Locales[ID/EN localization catalog]
  API --> Response[Stable JSON envelope]
```

## Module responsibilities

| Module | Responsibility |
|---|---|
| `src/api/` | HTTP app, route validation, API-key policy, readiness and response mapping |
| `src/domain/` | Observation parsing, fitness/activity rules and health screening |
| `src/data/` | Dataset schema, feature engineering, quality assessment and motion features |
| `src/ml/` | Training, artifact loading, compatibility gates, inference, evaluation and segmentation |
| `src/services/` | `analyze`/prediction orchestration and deterministic response envelope |
| `src/config.py` | Feature names, model paths and supported activity configuration |
| `src/contracts.py` | Stable client contract values |
| `src/localization.py` | ID/EN human-readable labels, explanations and safety text |
| `tests/` | Schema, feature, model, API and service behavior |

## Result precedence

Input is parsed and quality assessed before rules and model inference. Invalid input is rejected with a stable reason. Deterministic screening remains separately visible; a model section is added only when registry artifacts pass compatibility checks. Model predictions do not override rule-based health screening. A rejected or unavailable registry should be distinguishable from an empty prediction.

## Artifact governance

Treat `models/*.joblib` as versioned build outputs bound to a compatible Python/scikit-learn runtime. Metadata records model version, features, training time, evaluation and limitations. Reject artifacts with feature/version mismatch. Retraining must regenerate metadata and reports and be reproducible from a documented dataset input and command.

## Security and operations

When configured, `FITSENSE_ML_API_KEY` is required by `/analyze` and `/predict`; `/health` and `/models` are readiness/status endpoints described by the current API contract. Keep the key out of source and CI logs. Deploy behind HTTPS and restrict service-to-service access. Monitor errors and latency without logging raw health payloads.

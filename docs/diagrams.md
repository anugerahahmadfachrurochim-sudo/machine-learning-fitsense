# ML use case, class, activity and data flow diagrams

## Use cases

```mermaid
flowchart LR
  Engineer((ML engineer)) --> U1[Generate or validate dataset]
  Engineer --> U2[Train and evaluate models]
  Engineer --> U3[Inspect reports and model card]
  Engineer --> U4[Build segment analysis]
  Backend((Spring Boot backend)) --> U5[Analyze validated observation]
  Backend --> U6[Predict from compatible artifact]
  Backend --> U7[Classify motion window]
  U5 --> API[FastAPI]
  U6 --> API
  U7 --> API
  API --> Registry[Model registry]
```

## Class/responsibility diagram

```mermaid
classDiagram
  class ObservationSchema {
    +parse_observation(payload)
  }
  class DataQuality {
    +assess_observation_quality(observation)
  }
  class FitnessRules {
    +classify_activity(observation)
  }
  class HealthScreening {
    +screen_health(observation, locale)
  }
  class AnalysisService {
    +analyze(payload, locale)
  }
  class ActivityPredictor {
    +predict(activity, locale)
  }
  class ModelRegistry {
    +load_compatible_artifacts()
    +metadata()
  }
  class LocalizationCatalog {
    +text(key, locale)
  }
  AnalysisService --> ObservationSchema
  AnalysisService --> DataQuality
  AnalysisService --> FitnessRules
  AnalysisService --> HealthScreening
  AnalysisService --> ActivityPredictor
  ActivityPredictor --> ModelRegistry
  HealthScreening --> LocalizationCatalog
  ActivityPredictor --> LocalizationCatalog
```

## Training activity

```mermaid
flowchart TD
  A[Generate synthetic or prepare consented labeled input] --> B[Validate schema, nulls, ranges and duplicates]
  B --> C{Dataset valid?}
  C -->|No| D[Stop and report validation errors]
  C -->|Yes| E[Split train and holdout data]
  E --> F[Fit feature pipeline and target estimators]
  F --> G[Evaluate each target and baseline]
  G --> H[Write artifacts, metadata and reports]
  H --> I[Compatibility/readiness gate]
  I --> J[Review model card and limitations]
```

## Inference activity

```mermaid
flowchart TD
  A[POST payload and locale] --> B[Parse and validate]
  B --> C{Malformed or out of range?}
  C -->|Yes| D[Stable validation failure]
  C -->|No| E[Assess source, timestamp and completeness]
  E --> F[Run deterministic rules and health screen]
  F --> G{Artifact registry compatible?}
  G -->|No| H[Rules-only response with model status]
  G -->|Yes| I[Run appropriate estimators]
  I --> J[Attach confidence, evidence and version]
  H --> K[Localize and include disclaimers]
  J --> K
```

## Data lifecycle

```mermaid
flowchart LR
  Export[App export / synthetic generator] --> Validate[Dataset schema validator]
  Validate --> CSV[(Training CSV)]
  CSV --> Train[Train and evaluate]
  Train --> Artifact[(Model artifacts + metadata)]
  Artifact --> Registry[Runtime compatibility gate]
  Request[Backend request] --> API[FastAPI contract validation]
  API --> Registry
  Registry --> Result[Localized response with evidence and limitations]
```

The training dataset is not the runtime database. The ML service reads model artifacts and receives a request payload; PostgreSQL ownership remains with backendfitsense.

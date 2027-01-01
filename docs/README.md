# FitSense ML documentation

This directory documents training data, feature validation, inference contracts, service boundaries and model limitations. It supports the [ML project README](../README.md); source and artifact metadata remain authoritative.

| Guide | Purpose |
|---|---|
| [System architecture](architecture.md) | Runtime layers and modules |
| [Training pipeline](pipeline-flow.md) | Dataset generation, validation, training and reports |
| [Inference flow](inference-flow.md) | Rules, model registry and response flow |
| [API contract](api-contract.md) | HTTP routes, payloads and response semantics |
| [Data dictionary](data_dictionary.md) | Input fields, targets and screening statuses |
| [Diagrams](diagrams.md) | Use cases, classes, activity and data flow |
| [Data directory guide](../data/README.md) | Dataset purpose, lineage and handling |

## Scope / cakupan

ML output is an educational fitness estimate or screening signal, not diagnosis, treatment, or medical advice. Bootstrap records and rule-derived labels are synthetic. Do not claim clinical validity or make a health decision from confidence scores.

The API supports Indonesian (`id`) and English (`en`). Machine IDs, model versions and field names remain stable; display text is localized. Missing input is reported as missing, not described as measured.

---
layout: default
title: ML API contract
---
# ML API contract

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness |
| `GET /models` | Model metadata and compatibility/readiness status |
| `POST /analyze` | Deterministic screening envelope plus compatible model section |
| `POST /predict` | Full trained-model prediction; unavailable when registry rejects artifacts |
| `POST /motion/predict` | Backend fallback classification for validated motion sample windows |

Use locale `id` or `en`. Machine IDs and enums are stable; display text localizes. `evidence.suppliedFields` lists caller-provided measurements and `missingFields` identifies absent inputs. A confidence score is a model score and not medical certainty. The response retains disclaimers.

When `FITSENSE_ML_API_KEY` is configured, the contract requires `x-api-key` for `/analyze` and `/predict`; current route code is authoritative for other routes. Never publish key values. Full JSON examples are in repository `docs/api-contract.md`.

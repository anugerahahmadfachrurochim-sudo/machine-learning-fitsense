---
layout: default
title: ML data and safety
---
# ML data and safety

The bootstrap dataset is synthetic and rule-derived labels do not establish real-world accuracy. The `data/` directory guide describes dataset roles, import constraints, schema checks and lineage. Never commit personal health exports or unredacted examples.

Each result should preserve input evidence (supplied versus missing), source, timestamp, quality, rule/model version, status and locale. A confidence score is an estimator score, not a probability of health or medical certainty. The system must not claim that it measured an organ or diagnosed a condition.

See [Data dictionary](data-dictionary.md), [API contract](api-contract.md), and the repository model-card artifact at `reports/model_card.md`.

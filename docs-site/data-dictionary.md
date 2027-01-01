---
layout: default
title: ML data dictionary
---
# ML data dictionary

Input groups include identity/context, activity, body metrics, vitals, lab indicators, lifestyle and symptoms. Common fields include `activity_kind`, `duration_minutes`, `distance_km`, `speed_kmh`, `body_weight_kg`, `average_heart_rate`, `systolic_bp`, `spo2_percent`, `sleep_hours`, and symptom flags. The exact accepted input is defined by the observation schema and API contract; the generated CSV has its own schema and target columns.

CSV targets include calories (regression), intensity (classification), fitness score (regression), cardiovascular and metabolic screening signals, symptom risk level, and organ-screening JSON. Screening statuses are interpreted from reported data and may be insufficient; they do not represent direct organ measurement.

See generated CSV header and the `docs/data_dictionary.md` source file in the repository for complete units and Indonesian/English labels.

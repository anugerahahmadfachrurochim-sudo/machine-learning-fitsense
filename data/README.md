# FitSense ML data directory

## Dataset inventory

| Path | Purpose | Training status |
|---|---|---|
| `activity_health_dataset.csv` | Generated bootstrap observations, features and target labels | Current synthetic demonstration dataset; validate with `src.data.data_schema.validate_dataset` before use |
| `goal_tutorial_dataset.json` | Goal/tutoring content data | Content/training support only; inspect its schema before consuming |
| `legacy/activity_dataset.csv` | Historical pre-current-schema dataset | Legacy and invalid for current training contract; reference only |

Dataset counts and validation outcomes can change when files are regenerated. Use the actual file and validator output instead of copying old row/column counts into reports.

## Current CSV structure

The current generated CSV has identity/context, activity, body metrics, vital/lab inputs, lifestyle/symptom inputs, and targets. Its header is the exact field inventory. The companion [data dictionary](../docs/data_dictionary.md) provides bilingual field descriptions. Current generated target columns include `calories`, `intensity`, `fitness_score`, `cardiovascular_screening`, `metabolic_screening`, `symptom_risk_level`, and `organ_screening_json`.

Some observation API fields are intentionally absent from a particular training CSV version. Do not assume API payload fields and CSV columns are identical; use `src/contracts.py`, the schema and the documented model feature metadata.

## Regenerate bootstrap data

From the `machine-learning-fitsense/` directory:

```powershell
python generate_dataset.py --rows 20000 --output data/activity_health_dataset.csv
```

Generated user IDs, values and labels are synthetic and rule-derived. Synthetic data is useful for exercising a pipeline, but it does not demonstrate real-world accuracy, fairness, calibration or clinical performance.

## Import exported observations

```powershell
python build_dataset_from_export.py <export-folder-or-json> --output data/real_dataset.csv
```

Use only authorized exports. Review the export format and builder behavior first. The builder is documented to emit values actually recorded and report missing features rather than invent values. De-identify and minimize the data; do not commit real personal health data to this repository. Keep any authorized sensitive dataset in approved restricted storage.

## Validation and lineage checklist

Before training, record:

1. Dataset origin and authorization/consent basis.
2. Schema version and field units.
3. Whether rows are synthetic, rule-derived or professionally labeled real data.
4. Deduplication, missingness, allowed ranges and label provenance.
5. Split strategy that prevents user leakage between train and holdout data.
6. Dataset checksum, generation/import command and code revision.
7. Evaluation population, limitations and known bias risks.

The pipeline validates data before writing models. A failed schema check must stop training; do not silently coerce bad units or replace unknown values with measurements.

## Data flow

```mermaid
flowchart LR
  Generator[synthetic generator] --> CSV[(activity_health_dataset.csv)]
  Export[authorized app export] --> Builder[export builder]
  Builder --> CSV
  CSV --> Validator[dataset schema and quality checks]
  Validator --> Trainer[train.py]
  Trainer --> Models[(models + metadata)]
  Trainer --> Reports[(reports and model card)]
```

The ML data directory is not the application database. Runtime inference receives a request from backendfitsense and loads reviewed model artifacts; backend owns PostgreSQL persistence.

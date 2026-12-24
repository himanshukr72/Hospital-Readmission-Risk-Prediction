# FT-Transformer experiment (isolated)

This branch adds an independent FT-Transformer research experiment. It does not modify
or replace the existing baseline/advanced pipelines, their model artifacts, reports,
API, or dashboard.

## Install

From the repository root:

```bash
python -m pip install -r requirements.txt -r requirements-transformer.txt
```

## Run

Full eligible cohort:

```bash
python -m src.transformer_experiment --data data/raw/diabetic_data.csv
```

Smoke run (3,000 sampled patients):

```bash
python -m src.transformer_experiment --quick --data data/raw/diabetic_data.csv
```

Optional hyperparameters:

```bash
python -m src.transformer_experiment --epochs 80 --batch-size 512 --d-model 64 --heads 4 --layers 3 --dropout 0.15
```

The implementation uses feature tokenization: each numeric feature gets a learned
value projection and each categorical feature gets its own embedding table. A CLS
token and Transformer encoder aggregate the feature tokens. The loss is
positive-class-weighted binary cross entropy; AdamW, gradient clipping and
early stopping are used.

## Evaluation design

- Uses the repository's target definition: `readmitted == "<30"`.
- Applies the same mapped discharge exclusions and existing `src.features.features`
  transformation as the repository.
- Splits by patient using `StratifiedGroupKFold`; no patient is shared across
  fit, early-stopping, calibration, threshold-selection or test partitions.
- Numeric statistics and categorical vocabularies are fitted on the fit partition
  only. Unknown categories map to index zero.
- Uses a separate calibration partition for sigmoid (Platt) calibration and a
  separate threshold-selection partition for F1 threshold selection.
- Test metrics include ROC-AUC, average precision (PR-AUC convention), precision,
  recall, F1, specificity, Brier score and confusion matrix.

## Output

- `reports/transformer/metrics.json`
- `reports/transformer/training_history.csv`
- `models/transformer/ft_transformer.pt`

The `--quick` run writes to corresponding `*_quick` folders. These are not
committed by this branch; generated patient-derived artifacts remain local.

## Important caveats

This is an experimental baseline, not a guaranteed improvement over XGBoost or
stacking. Compare it against existing models only on the same cohort and split.
The repository's historical test partition has already been examined, so a new
independent temporal or external cohort is needed for an unbiased final claim.
The UCI data are historical and this model is not clinically validated.

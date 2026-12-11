# XGBoost and CatBoost validation comparison

XGBoost had higher validation PR-AUC at all three observation windows. At 1h it identified 50 of the 80 alerts as fraud, compared with 44 for CatBoost. At 6h and end of day, both models identified 50 of 80 alerts as fraud.

| Window | Model | PR-AUC | ROC-AUC | Top-10 precision | Correct alerts |
| --- | --- | ---: | ---: | ---: | ---: |
| 1h | XGBoost | 0.5014 | 0.9307 | 62.50% | 50/80 |
| 1h | CatBoost | 0.3931 | 0.9291 | 55.00% | 44/80 |
| 6h | XGBoost | 0.5928 | 0.9408 | 62.50% | 50/80 |
| 6h | CatBoost | 0.5497 | 0.9375 | 62.50% | 50/80 |
| End of day | XGBoost | 0.6887 | 0.9669 | 62.50% | 50/80 |
| End of day | CatBoost | 0.6765 | 0.9665 | 62.50% | 50/80 |

The existing end-of-day HistGradientBoosting baseline reached 0.6874 PR-AUC and 50/80 correct alerts on the same validation cohort. These results inform model selection. The held-out split remains reserved for final evaluation.

## Evaluation protocol

- Train a separate model for each window with the 15 approved features, median imputation, and seed 44.
- Compare depths 4 and 6 using average precision in three training folds. Keep related simulation variants together. Refit the selected depth on all eligible training rows. Both models selected depth 6 in all three windows.
- Require complete observation windows at 1h and 6h for training and validation. The end-of-day comparison includes partial observations from the nominal 24h rows.
- Use 300 boosting rounds and a learning rate of 0.05. XGBoost uses `scale_pos_weight=1.0`. CatBoost uses balanced class weights.
- Rank SIMs within each simulation run and observation day. Allow up to ten alerts per run and day. The eight validation runs provided 80 alert slots for each model and window.

| Window | Training rows | Validation rows | Fraud rows in validation |
| --- | ---: | ---: | ---: |
| 1h | 191,740 | 41,199 | 610 |
| 6h | 170,064 | 36,521 | 610 |
| End of day | 192,977 | 41,476 | 610 |

## Reproduce locally

From the repository root, use Python 3.12 in a virtual environment and install the versions used for this comparison.

```powershell
python -m pip install -r requirements-colab.txt xgboost==3.4.1 catboost==1.2.10
python -m src.models.boosting_validation --processed-dir data/processed --threads 4
```

The command writes aggregate metrics to `data/processed/boosting_validation.csv`. Use `--output` to choose a different path. It reads only `train_features.parquet` and `validation_features.parquet`. The candidate checkpoints from the original run are local.

The table above uses the processed exports available at commit `95b7f44`, before the later split updates. To reproduce the numbers, use the same exports. Regenerating from newer split code can produce a different validation cohort.

| Original export | SHA-256 |
| --- | --- |
| `train_features.parquet` | `60a9854e6fdb2ed3b7a6f9339027cfcf34e8a4ee1ed342b50f96f7462853a276` |
| `validation_features.parquet` | `ff853f1e67473b28e5d4a533289d48f89104d5dde7cf66a3afcde086771dd193` |

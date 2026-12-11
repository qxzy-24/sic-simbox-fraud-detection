# XGBoost and CatBoost validation with data volume

This comparison uses the grouped FraudZen exports built from `48e201d` and all 16 approved features. The earlier 15-feature comparison used a different split and a different tuning setup. It remains a record of that experiment.

## Validation ranking

Top-10 is the number of correct alerts across eight validation runs, with ten review slots per run. One run has only five fraudulent SIMs, so 75 correct alerts out of 80 is the maximum on this validation set. Both models reach that limit by 6h.

| Window | Model | Unseen PR-AUC | Unseen correct alerts | All-SIM PR-AUC | All-SIM correct alerts |
| --- | --- | ---: | ---: | ---: | ---: |
| 1h | XGBoost | 0.9452 | 71/80 | 0.9304 | 71/80 |
| 1h | CatBoost | 0.9515 | 68/80 | 0.9281 | 69/80 |
| 6h | XGBoost | 0.9895 | 75/80 | 0.9865 | 75/80 |
| 6h | CatBoost | 0.9883 | 75/80 | 0.9820 | 75/80 |
| End of day | XGBoost | 0.9930 | 75/80 | 0.9903 | 75/80 |
| End of day | CatBoost | 0.9943 | 75/80 | 0.9904 | 75/80 |

[Full validation ranking CSV](boosting_validation_ranking.csv)

## Cumulative detection at 6h

At the provisional threshold of 0.5, both models meet the 80% detection target on unseen and all validation SIMs. XGBoost has a lower false-positive rate at this operating point. Compare thresholds at a matched detection rate before choosing a model and threshold.

| Model | Unseen detection | Unseen false-positive rate | All-SIM detection | All-SIM false-positive rate |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 97.30% (792/814) | 1.05% | 97.43% (833/855) | 0.40% |
| CatBoost | 99.51% (810/814) | 14.24% | 99.53% (851/855) | 13.20% |

[Full cumulative 1h and 6h validation CSV](boosting_cumulative_detection.csv)

## Reproduce locally

Use Python 3.12 and the grouped Parquet exports with `data_volume`. All candidates use median imputation and the same 16 approved features. Depths 4 and 6 are compared in three training folds using average precision. Related simulation variants stay in the same fold. Each tuning fold scores only SIMs absent from its fit rows. The winning depth is refitted on all eligible training rows before validation scoring.

Strict 1h and 6h results use complete observations. Incomplete validation rows are retained with blank scores for cumulative censoring. End-of-day ranking includes partial observations. Unseen validation SIMs are those marked `seen_in_train=False`.

```powershell
python -m pip install -r requirements-colab.txt xgboost==3.4.1 catboost==1.2.10
python -m src.models.boosting_validation --processed-dir PATH_TO_GROUPED_EXPORTS --threads 4 --threshold 0.5
```

The command writes `validation_ranking.csv` and `cumulative_detection.csv` under `data/processed/boosting_validation/`. Use `--output-dir` to choose a fresh location. It reads only the training and validation exports and writes only aggregate metrics.

| Input export | SHA-256 |
| --- | --- |
| `train_features.parquet` | `6c26690d8f68707a3afae2c8261fb456132cab1016abe855cae64f82d063068f` |
| `validation_features.parquet` | `bd9c8db28b6fb71017e7fbf06a5e162824dcaf45756c88e6053549b61ec19005` |

The held-out test remains reserved for final evaluation. The trained checkpoints and row-level predictions remain local.

Source data · FraudZen synthetic call records by Anne Josiane Kouam, Aline Carneiro Viana, and Alain Tchana. Voyager grouped the records into per-SIM observation windows and calculated the validation metrics above. [FraudZen dataset](https://zenodo.org/records/15706356) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

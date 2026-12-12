# VOYAGER – Kumo Error Analysis (Final Test)

**Scope:** Existing Test prediction files only. No retraining, no threshold adjustment, and no additional experiment was run.

## 1. Integrity checks

- Kumo rows: 117,024.
- XGBoost rows: 117,024; CatBoost rows: 117,024 (each).
- One-to-one alignment by `(run_id, sim_id, window_hours)` succeeded for all 117,024 rows.
- `is_fraud`, `seen_in_train`, and `observation_day` match between Kumo and each boosting model.
- Duplicate keys within each model: zero.
- The analysis uses each model’s frozen threshold saved in its prediction CSV.

## 2. Unseen Test performance

| Window | Model | PR-AUC | Precision | Recall | FPR | FN | FP |
|---|---|---:|---:|---:|---:|---:|---:|
| 1h | Kumo | 0.9223 | 86.74% | 78.78% | 0.50% | 111 | 63 |
| 1h | catboost | 0.9354 | 85.29% | 83.17% | 0.60% | 88 | 75 |
| 1h | xgboost | 0.9233 | 80.04% | 84.32% | 0.88% | 82 | 110 |
| 6h | Kumo | 0.9827 | 91.31% | 94.46% | 0.42% | 29 | 47 |
| 6h | catboost | 0.9836 | 88.97% | 97.13% | 0.57% | 15 | 63 |
| 6h | xgboost | 0.9797 | 82.04% | 96.94% | 1.00% | 16 | 111 |
| 24h | Kumo | 0.9933 | 90.37% | 98.66% | 0.44% | 7 | 55 |
| 24h | catboost | 0.9956 | 90.43% | 99.43% | 0.44% | 3 | 55 |
| 24h | xgboost | 0.9804 | 84.09% | 95.98% | 0.75% | 21 | 95 |

The Unseen cohort contains 523 fraud SIM observations in each window. The candidate population size differs by window (normal SIM counts differ), so interpret PR-AUC alongside the fraud prevalence and operational metrics.

## 3. Where Kumo misses fraud (Unseen, by family)

| Window | Family | Fraud cases | Kumo FN | Kumo Recall | XGBoost FN | CatBoost FN |
|---|---|---:|---:|---:|---:|---:|
| 1h | advanced_mobility | 48 | 17 | 64.58% | 7 | 8 |
| 1h | advanced_social | 98 | 64 | 34.69% | 52 | 60 |
| 1h | advanced_traffic | 143 | 0 | 100.00% | 0 | 0 |
| 1h | all_advanced | 141 | 1 | 99.29% | 0 | 0 |
| 1h | all_naive | 93 | 29 | 68.82% | 23 | 20 |
| 6h | advanced_mobility | 48 | 5 | 89.58% | 2 | 3 |
| 6h | advanced_social | 98 | 4 | 95.92% | 1 | 1 |
| 6h | advanced_traffic | 143 | 0 | 100.00% | 0 | 0 |
| 6h | all_advanced | 141 | 0 | 100.00% | 2 | 0 |
| 6h | all_naive | 93 | 20 | 78.49% | 11 | 11 |
| 24h | advanced_mobility | 48 | 0 | 100.00% | 0 | 0 |
| 24h | advanced_social | 98 | 1 | 98.98% | 0 | 0 |
| 24h | advanced_traffic | 143 | 0 | 100.00% | 0 | 0 |
| 24h | all_advanced | 141 | 3 | 97.87% | 19 | 1 |
| 24h | all_naive | 93 | 3 | 96.77% | 2 | 2 |

### Key findings

- **1h is the main Kumo weakness:** 111 Unseen fraud cases are missed. Advanced Social accounts for 64/111 (57.7%); All Naive accounts for 29/111 (26.1%); Advanced Mobility accounts for 17/111 (15.3%). Together, Advanced Social and All Naive account for 83.8% of Kumo 1h false negatives.
- **Advanced Social at 1h:** Kumo misses 64/98 (Recall 34.7%), versus XGBoost 52/98 (46.9%) and CatBoost 60/98 (38.8%). This is the clearest targeted weakness.
- **6h:** Kumo misses 29/523 fraud cases. All Naive contributes 20/29 (69.0%); Advanced Social contributes only 4/98 misses.
- **24h:** Kumo misses 7/523 cases: 3 All Advanced, 3 All Naive, and 1 Advanced Social. CatBoost misses 3, while XGBoost misses 21.

## 4. Model disagreement on fraud cases

| Window | All 3 miss | Kumo only misses | XGBoost only misses | CatBoost only misses |
|---|---:|---:|---:|---:|
| 1h | 63 | 30 | 5 | 1 |
| 6h | 13 | 15 | 3 | 1 |
| 24h | 3 | 2 | 16 | 0 |

At 1h, 63 fraud cases are missed by all three models, which suggests a shared hard subset under the current features and thresholds. Another 30 are missed only by Kumo while both boosting models catch them; this is the most direct Kumo-specific opportunity. At 24h, CatBoost catches all four cases Kumo misses that are not missed by all three.

## 5. False-positive trade-off

| Window | Kumo FP | XGBoost FP | CatBoost FP |
|---|---:|---:|---:|
| 1h | 63 | 110 | 75 |
| 6h | 47 | 111 | 63 |
| 24h | 55 | 95 | 55 |

Kumo generates fewer false positives than XGBoost and CatBoost at 1h and 6h, while also missing more fraud cases. At 24h, Kumo and CatBoost have the same FP count (55), but CatBoost misses fewer fraud cases (3 vs 7). The operating-point comparison therefore shows a precision/recall trade-off rather than a single universally best model.

## 6. Practical conclusion

1. Retain the current Test results as the locked final evaluation; do not use Test errors to tune thresholds or add features.
2. The highest-priority Kumo weakness is 1h Advanced Social, followed by 1h All Naive and 6h All Naive.
3. The current prediction CSVs do not contain raw feature values, so this analysis identifies *where* Kumo fails, not the causal feature-level reason. A feature-cause claim would require joining these case IDs to the matching processed feature table; it is not necessary to complete this model-comparison deliverable.
4. For project submission, report that Kumo offers lower Unseen false-positive counts at 1h/6h, while CatBoost leads Unseen Recall/PR-AUC across the windows under the frozen operating thresholds. Avoid claiming Kumo is the overall winner.

## 7. Files in this package

- `test_metrics_all_unseen.csv`: recomputed metrics for All and Unseen cohorts.
- `unseen_metrics_by_family.csv`: family-level FN/FP/Recall/FPR.
- `unseen_error_overlap_patterns.csv`: shared and model-specific error patterns.
- `unseen_misclassified_cases.csv`: row-level Unseen cases where at least one model is wrong.
- `joined_test_predictions.csv`: aligned Kumo, XGBoost, CatBoost scores and predictions.
- `kumo_false_negatives_by_family.csv`: compact Kumo FN table.

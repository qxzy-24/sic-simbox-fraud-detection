
# H1 - Validation Threshold Optimization

## Objective

Identify candidate decision thresholds that achieve
the required cumulative fraud detection rate by six
hours while minimizing false-positive counts.

Responsible member: Hamzah Shammout

Date: December 11, 2026

## Evaluation Protocol

- Validation data only.
- Primary population: SIMs unseen during training.
- Secondary population: all represented SIMs.
- Strict complete 1h and 6h observation windows.
- Cumulative detection across both checkpoints.
- Incomplete observations remain censored.
- One shared threshold per candidate across both windows.
- Detection targets: 80%, 90%, 95% and 97%.

The cumulative score is the maximum of the valid
1h and 6h scores for each six-hour-eligible SIM.

The highest threshold satisfying the target in both
populations is calculated from the observed fraud scores.

This is a candidate operating-point analysis,
not a final model-selection decision.

## Validation Population

| Population | Eligible fraud at 6h | Eligible normal at 6h | Fraud prevalence |
|---|---:|---:|---:|
| Unseen SIMs | 814 | 10,894 | 6.9525% |
| All SIMs | 855 | 35,079 | 2.3794% |

Counts represent SIM-run pairs rather than globally
unique subscriber numbers.

## XGBoost Results - Unseen SIMs

| Target | Threshold | Detection | TP | FP | FPR |
|---|---:|---:|---:|---:|---:|
| 80% | 0.986679 | 80.10% | 652 | 0 | 0.0000% |
| 90% | 0.930028 | 90.05% | 733 | 8 | 0.0734% |
| 95% | 0.822730 | 95.21% | 775 | 32 | 0.2937% |
| 97% | 0.625397 | 97.05% | 790 | 58 | 0.5324% |

## CatBoost Results - Unseen SIMs

| Target | Threshold | Detection | TP | FP | FPR |
|---|---:|---:|---:|---:|---:|
| 80% | 0.993601 | 80.10% | 652 | 0 | 0.0000% |
| 90% | 0.985526 | 90.05% | 733 | 16 | 0.1469% |
| 95% | 0.974496 | 95.09% | 774 | 48 | 0.4406% |
| 97% | 0.874278 | 97.05% | 790 | 225 | 2.0654% |

Thresholds are rounded for presentation only.
Use full-precision values from the generated CSV
for actual evaluation.

## All-SIM Results

| Target | XGBoost TP | XGBoost FP | CatBoost TP | CatBoost FP |
|---|---:|---:|---:|---:|
| 80% | 688 | 0 | 688 | 0 |
| 90% | 773 | 8 | 772 | 16 |
| 95% | 816 | 32 | 815 | 79 |
| 97% | 831 | 75 | 831 | 536 |

## Observations

Both boosted models meet the minimum 80% six-hour
validation detection target with zero observed
false positives at their corresponding thresholds.

XGBoost produces fewer false positives at the
higher detection targets in this experiment.

At the 97% target, both models detect 790 of 814
eligible unseen fraudulent SIMs.

XGBoost produces 58 false positives, compared with
225 for CatBoost.

This represents approximately 74.2% fewer false
positives for XGBoost at this operating point.

## Reproducibility

Reusable implementation:

    src/evaluation/threshold_analysis.py

Regression tests:

    tests/test_threshold_analysis.py

Verification:

- 11 threshold-specific tests passed.
- 171 complete project tests passed.
- All 32 original evaluation rows reproduced.
- Detection, false-positive and censoring counts matched.
- Numerical thresholds matched within floating-point tolerance.

## Limitations

- These are validation-optimized operating points.
- Zero validation false positives do not guarantee
  zero future false positives.
- Thresholds are specific to the candidate model
  and its score distribution.
- Threshold-based alerts are distinct from the
  top-10 analyst review budget.
- Kumo Tabular results are pending.
- Prediction metadata verification does not independently
  establish the training provenance of a candidate.
- Final performance must be evaluated using a frozen
  model and threshold on the reserved test partition.

## Conclusion

The reusable evaluator supports model-independent
validation threshold analysis.

Final model selection remains pending the Kumo
comparison and the agreed PR-AUC and top-10
precision criteria.

No final model or threshold has been selected.

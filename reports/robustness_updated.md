
# H4 - Updated Robustness Evaluation

Responsible member: Hamzah Shammout
Date: December 11, 2026

## Objective

Evaluate whether models trained exclusively on naive
SIM-box fraud can generalize to unfamiliar advanced
fraud strategies.

## Experimental Protocol

- Train exclusively on naive training simulations.
- Fit preprocessing using naive training observations only.
- Evaluate independent naive and advanced validation runs.
- Exclude all incomplete six-hour observations.
- Use all 16 approved behavioral features.
- Use fixed model parameters without advanced validation tuning.
- Do not evaluate the held-out test partition.
- Do not modify final model checkpoints.

## Model Configurations

Both boosted models use:

- 300 boosting iterations
- Maximum depth: 4
- Learning rate: 0.05
- Random seed: 44
- Classification threshold: 0.5
- Daily analyst alert budget: 10

XGBoost uses scale_pos_weight=1.0.
CatBoost uses balanced automatic class weights.

These are experimental models rather than final deployment
checkpoints.

## Training Population

| Item | Count |
|---|---:|
| Naive training runs | 8 |
| Advanced training runs excluded | 30 |
| Eligible training SIM-run pairs | 26144 |
| Fraudulent pairs | 799 |
| Normal pairs | 25345 |
| Incomplete training observations excluded | 3644 |
| Unique subscriber IDs in naive fitting data | 5041 |

Both experiments used the same training population.

## Evaluation Populations

1. new_sims:
   Subscribers absent from the complete training partition.
   This is the primary project evaluation population.

2. all_sims:
   All represented subscribers in validation.

3. naive_fit_unseen:
   Subscribers absent from the actual naive-only fitting
   population.

The third population is specific to the robustness experiment.

## Primary Validation Population

| Scenario | Runs | Eligible pairs | Fraud pairs | Prevalence |
|---|---:|---:|---:|---:|
| Naive | 1 | 1439 | 49 | 3.41% |
| Advanced combined | 7 | 10269 | 765 | 7.45% |
| Advanced mobility | 1 | 1672 | 146 | 8.73% |
| Advanced social | 2 | 2928 | 140 | 4.78% |
| Advanced traffic | 2 | 2791 | 195 | 6.99% |
| All advanced | 2 | 2878 | 284 | 9.87% |

Counts represent SIM-run pairs, not globally unique
subscriber numbers.

Advanced combined is an aggregate of the four advanced
scenario families.

## Primary Results - PR-AUC

| Scenario | XGBoost | CatBoost |
|---|---:|---:|
| Naive | 0.5922 | 0.5344 |
| Advanced combined | 0.2302 | 0.2648 |
| Advanced mobility | 0.9544 | 0.9568 |
| Advanced social | 0.0761 | 0.1315 |
| Advanced traffic | 0.0699 | 0.1094 |
| All advanced | 0.1001 | 0.1540 |

## Primary Results - ROC-AUC

| Scenario | XGBoost | CatBoost |
|---|---:|---:|
| Naive | 0.9795 | 0.9800 |
| Advanced combined | 0.3766 | 0.5937 |
| Advanced mobility | 0.9934 | 0.9938 |
| Advanced social | 0.6614 | 0.8101 |
| Advanced traffic | 0.1153 | 0.4124 |
| All advanced | 0.1045 | 0.4063 |

## Primary Results - Recall at Threshold 0.5

| Scenario | XGBoost | CatBoost |
|---|---:|---:|
| Naive | 30.61% | 100.00% |
| Advanced combined | 16.99% | 19.48% |
| Advanced mobility | 86.99% | 98.63% |
| Advanced social | 2.14% | 3.57% |
| Advanced traffic | 0.00% | 0.00% |
| All advanced | 0.00% | 0.00% |

## Primary Results - False Positive Rate

| Scenario | XGBoost | CatBoost |
|---|---:|---:|
| Naive | 0.65% | 11.37% |
| Advanced combined | 0.66% | 11.60% |
| Advanced mobility | 0.59% | 10.29% |
| Advanced social | 0.65% | 11.23% |
| Advanced traffic | 0.69% | 12.17% |
| All advanced | 0.69% | 12.18% |

Values are rounded from the displayed experiment results.

## Analyst Alert Budget

| Scenario | XGBoost Precision@10 | CatBoost Precision@10 |
|---|---:|---:|
| Naive | 40.00% | 40.00% |
| Advanced combined | 18.57% | 18.57% |
| Advanced mobility | 100.00% | 100.00% |
| Advanced social | 15.00% | 15.00% |
| Advanced traffic | 0.00% | 0.00% |
| All advanced | 0.00% | 0.00% |

Top-10 alerts are evaluated separately from
threshold-based classification.

## Population-Level Comparison

| Population | Model | Naive PR-AUC | Advanced PR-AUC |
|---|---|---:|---:|
| Globally unseen | XGBoost | 0.5922 | 0.2302 |
| Globally unseen | CatBoost | 0.5344 | 0.2648 |
| All SIMs | XGBoost | 0.4990 | 0.1854 |
| All SIMs | CatBoost | 0.3378 | 0.1914 |
| Naive-fit unseen | XGBoost | 0.5984 | 0.2318 |
| Naive-fit unseen | CatBoost | 0.5422 | 0.2670 |

## Main Findings

Both models exhibit substantial performance degradation
when evaluated on advanced strategies after naive-only
training.

For globally unseen subscribers, XGBoost PR-AUC declines
from 0.5922 to 0.2302.

CatBoost PR-AUC declines from 0.5344 to 0.2648.

Both models retain strong performance on the available
advanced mobility validation run.

Both struggle substantially with advanced social fraud.

Neither model detects fraudulent observations in the
advanced traffic and all-advanced groups at threshold 0.5.

Poor ranking metrics indicate that these difficulties
cannot be explained solely by threshold choice.

The observed degradation occurs across all three
subscriber populations.

## Implications

Training diversity is important for detecting multiple
SIM-box fraud strategies.

The results motivate inclusion of advanced fraud
simulations during model development.

Real deployment would also require ongoing evaluation
against changing fraud behavior and independent real-world
telecommunications data.

## Limitations

- All observations originate from synthetic simulations.
- The naive and advanced validation groups differ in
  fraud prevalence and scenario composition.
- Some scenario families contain only one validation run.
- The experiment uses one random seed and fixed
  hyperparameters.
- The classification threshold is provisional.
- Six-hour metrics are single-checkpoint classification
  results, not cumulative early-detection rates.
- Naive-only experimental models differ from full-training
  candidate models.
- The experiment does not isolate a causal effect of
  fraud strategy from training size or other differences.
- Kumo Tabular robustness has not been evaluated.
- No final held-out performance claims are made.

## Reproducibility

Implementation:

    src/evaluation/robustness.py

Regression tests:

    tests/test_robustness.py

Results directory:

    data/processed/robustness_updated/

Each model generated:

- Summary CSV
- Daily alert details CSV
- Naive versus advanced comparison CSV

Verification:

- 17 robustness regression tests passed.
- 175 complete project tests passed.
- Both boosted-model experiments completed.
- All available advanced validation families included.
- 18 scenario-population summary rows per model.

## Conclusion

Naive-only training provides insufficient generalization
to several advanced SIM-box fraud strategies.

The updated robustness implementation supports both
boosted candidates and all three subscriber populations.

The findings are based on validation experiments only.
Final model selection and reserved test evaluation
remain separate activities.



## Supplementary Experiment - Matched Training Comparison

A supplementary experiment compared the naive-only models
against the full-training boosted candidates using the same
reconstructed validation populations.

No models were retrained.

The full-training predictions were verified against the
local validation dataset using threshold_analysis.py.

All 36 scenario-population comparison rows passed checks
for eligible observation counts, fraud counts and run counts.

### Training Populations

| Training strategy | Eligible 6h pairs | Training runs |
|---|---:|---:|
| Naive-only | 26144 | 8 |
| Full training | 121022 | 38 |

### Matched PR-AUC Results - Globally Unseen SIMs

| Scenario | XGB naive fit | XGB full fit | CatBoost naive fit | CatBoost full fit |
|---|---:|---:|---:|---:|
| Naive | 0.5922 | 0.9840 | 0.5344 | 0.9922 |
| Advanced combined | 0.2302 | 0.9898 | 0.2648 | 0.9883 |
| Advanced mobility | 0.9544 | 0.9532 | 0.9568 | 0.9472 |
| Advanced social | 0.0761 | 1.0000 | 0.1315 | 0.9984 |
| Advanced traffic | 0.0699 | 1.0000 | 0.1094 | 1.0000 |
| All advanced | 0.1001 | 1.0000 | 0.1540 | 1.0000 |

Values are rounded to four decimal places.

### Interpretation

The combined advanced validation population contains
10269 eligible unseen SIM-run pairs, including 765 fraud
observations across seven simulation runs.

XGBoost PR-AUC improves by approximately 0.7596.

CatBoost PR-AUC improves by approximately 0.7235.

The largest improvements occur in advanced social,
advanced traffic and all-advanced scenarios.

Advanced mobility performance remains strong under both
training approaches and decreases slightly with full
training.

These findings support the importance of training on
diverse fraud strategies.

### Additional Limitations

- Evaluation populations were reconstructed using the
  same validation dataset and selection rules.
- Aggregate population counts were verified.
- Individual naive-only prediction exports were not
  retained for direct row-level comparison.
- Training population sizes and fitting configurations
  differ between the two approaches.
- The experiment does not isolate a causal effect of
  training diversity alone.
- Near-perfect synthetic validation results do not
  establish real-world generalization.
- PR-AUC measures ranking performance, not the percentage
  of fraudulent SIMs detected at a specific threshold.

### Saved Results

    data/processed/robustness_updated/matched_full_vs_naive_6h.csv

The output contains 36 comparison rows covering two
models, six scenario groups and three subscriber
populations.

No held-out test data was accessed.
No model checkpoints were modified.
No final model was selected.

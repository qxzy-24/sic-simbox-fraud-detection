
# H2 - Data Leakage and Dataset Integrity Audit

## 1. Audit Information

- Project: Voyager - AI Detection of SIM-Box Fraud
- Responsible member: Hamzah Shammout
- Role: Evaluation and Explainable AI Specialist
- Audit date: December 11, 2026
- Dataset: FraudZen
- Base repository commit: 48e201db
- Dataset updates: PR #25 and PR #26
- Status: Completed for the audited dataset version

### Verification Summary

| Verification | Result |
|---|---:|
| Complete automated test suite | 134 passed |
| New audit regression tests | 17 passed |
| Dataset integrity checks | 78 passed |
| Failed integrity checks | 0 |
| Methodological warnings | 7 |
| Approved behavioral features | 16 |
| Fraudulent SIM coverage | 99.5849% |

All implemented integrity checks passed. Remaining
methodological limitations are documented separately
and must be considered when interpreting performance.

## 2. Objective

The purpose of this audit is to identify and document
potential data leakage in:

- Dataset preparation.
- Behavioral feature extraction.
- Simulation splitting.
- Subscriber isolation.
- Observation-window construction.
- Model input selection.
- Preprocessing and evaluation.

The audit combines automated regression tests with
dataset-level inspection of all processed FraudZen
simulation runs.

No models were trained or scored during the
dataset-level integrity audit.

## 3. Dataset Overview

Each feature row represents a unique combination of:

- Simulation run identifier.
- SIM identifier.
- Observation window.

The nominal observation windows are 1, 6 and 24 hours.

### 3.1 Dataset Evolution

| Metric | Original | Updated |
|---|---:|---:|
| Simulation runs | 54 | 54 |
| SIM-run combinations | 276,305 | 218,930 |
| Feature rows | 828,915 | 656,790 |
| Represented fraud SIM-run pairs | 5,278 | 5,278 |
| Represented normal SIM-run pairs | 271,027 | 213,652 |
| Approved model features | 15 | 16 |

The updated subscriber-filtering protocol removes
57,375 normal SIM-run observations from the original
overall dataset population, equivalent to 172,125
feature rows across the three windows.

All represented fraudulent SIM-run combinations
are retained.

### 3.2 Current Dataset Distribution

| Metric | Train | Validation | Test |
|---|---:|---:|---:|
| Simulation runs | 38 | 8 | 8 |
| Feature rows | 412,560 | 122,130 | 122,100 |
| SIM-run combinations | 137,520 | 40,710 | 40,700 |
| Fraud observations | 3,868 | 855 | 555 |
| Normal observations | 133,652 | 39,855 | 40,145 |
| Fraud prevalence | 2.8127% | 2.1002% | 1.3636% |

Counts of SIM observations refer to SIM-run pairs,
not globally unique phone numbers.

### 3.3 Scenario Distribution

| Scenario family | Train | Validation | Test |
|---|---:|---:|---:|
| Advanced mobility | 8 | 1 | 1 |
| Advanced social | 6 | 2 | 2 |
| Advanced traffic | 6 | 2 | 2 |
| All advanced | 10 | 2 | 2 |
| All naive | 8 | 1 | 1 |
| Total | 38 | 8 | 8 |

The updated run assignment provides representation
of all five scenario families in every partition.

## 4. Code-Level Leakage Verification

The original leakage tests are implemented in:

    tests/test_feature_leakage.py

| Verification | Result |
|---|---|
| Feature independence from fraud labels | PASS |
| Future calls excluded from earlier features | PASS |
| Records at the observation cutoff excluded | PASS |
| Feature isolation between simulation runs | PASS |
| Identifiers and labels excluded from model inputs | PASS |
| Preprocessing fitted only on training data | PASS |
| Additional label metadata excluded | PASS |

Ground-truth labels are attached after behavioral
feature construction.

The tested preprocessing pipeline learns its
parameters from training data rather than validation
or test observations.

### 4.1 Additional Regression Tests

The extended audit is tested in:

    tests/test_leakage_audit.py

The 17 additional tests verify:

- Correct subscriber membership flags.
- Detection of incorrectly marked unseen subscribers.
- Detection of incorrectly marked seen subscribers.
- Rejection of missing subscriber metadata.
- Rejection of string-valued subscriber flags.
- Reporting of previously seen fraudulent subscribers.
- Reporting of validation/test subscriber overlap.
- Exact feature-copy matching.
- Rejection of invalid internet-volume values.
- Detection of decreasing cumulative internet volume.
- Historical test exposure detection.
- Evaluation population counts and censoring.

Results:

- 17 additional regression tests passed.
- 134 complete project tests passed.
- No automated test failures.

These results were obtained locally using
Python 3.12.6 on Windows.

## 5. Approved Behavioral Features

The model feature allowlist contains 16 features.

### Call Activity

- call_count
- out_calls
- in_calls
- out_in_ratio

### Call Duration

- total_duration_sec
- mean_duration_sec

### Timing

- night_calls
- night_call_share
- mean_inter_call_sec

### Mobility

- unique_cells
- cell_switches

### Internet Activity

- data_volume

### Graph Features

- out_contacts
- in_contacts
- contacts
- callback_share

Two redundant features remain excluded:

- unique_callees
- unique_callers

Identifiers, labels, split assignments, observation
metadata, subscriber membership flags and evaluation
scores are excluded from automatic model feature
selection.

The audit independently verified the expected
feature set and consistent feature ordering across
all three dataset partitions.

Result: PASS.

## 6. Dataset-Level Structural Integrity

| Check | Violations |
|---|---:|
| Missing SIM-window identifiers | 0 |
| Duplicate SIM-window rows | 0 |
| Incorrect split assignments | 0 |
| Invalid fraud labels | 0 |
| Inconsistent labels across windows | 0 |
| Invalid observation windows | 0 |
| Incomplete feature row sets | 0 |
| Missing observation metadata | 0 |
| Invalid observation timestamps | 0 |
| Incorrect completeness flags | 0 |
| Incorrect observed-hour values | 0 |
| Ground-truth label mismatches | 0 |
| Missing raw simulations | 0 |
| Unexpected simulations | 0 |

All 656,790 processed feature rows were included
in the dataset integrity audit.

### 6.1 Simulation Isolation

| Split comparison | Overlapping runs |
|---|---:|
| Train vs validation | 0 |
| Train vs test | 0 |
| Validation vs test | 0 |

The official run assignments match the processed
datasets.

No overlapping variant groups were identified under
the repository's implemented equivalence-group
definition.

This result does not independently establish that
every potentially related simulation is covered by
that grouping definition.

Result: PASS.

## 7. Subscriber Leakage Investigation

### 7.1 Original Leakage Problem

FraudZen repeats normal subscribers and their
behavioral records across multiple simulations.

Although the original dataset was separated by
simulation run, many normal validation observations
had identical feature values and subscriber
identifiers in training.

An independent comparison of the original dataset
found:

- Normal end-of-day validation observations: 40,866
- Exact same-number copies in training: 38,544
- Exact-copy rate: 94.32%

Consequently, run-level separation alone was
insufficient to guarantee unseen-subscriber
evaluation.

### 7.2 Updated Subscriber Protocol

PR #25 introduces deterministic phone-number
assignment using a seeded hash.

Normal training observations whose phone numbers
are assigned outside the training group are removed.

Fraudulent training observations are retained.

Validation and test retain their full represented
populations.

The seen_in_train metadata flag indicates whether
a phone number occurs in the retained training data.

Evaluation uses two populations:

1. New SIMs: phone numbers absent from training.
2. All SIMs: the complete evaluation population.

The new-SIM population is the primary evaluation
population for subscriber generalization.

The all-SIM population is a secondary evaluation
of the complete represented simulation population.

### 7.3 Independent Subscriber Verification

The audit independently recalculates training
membership from retained phone numbers instead of
trusting the stored seen_in_train flags.

| Metric | Validation | Test |
|---|---:|---:|
| Unique phone numbers | 6,507 | 6,503 |
| Previously seen phone numbers | 3,610 | 3,649 |
| New phone numbers | 2,897 | 2,854 |
| Incorrect membership flags | 0 | 0 |
| New numbers overlapping training | 0 | 0 |

All training observations are correctly marked as
seen.

The seen_in_train flag is excluded from the model
feature allowlist.

Result: PASS.

### 7.4 Exact Feature-Copy Verification

The corrected dataset was audited using all 16
approved behavioral features.

An exact copy requires the same phone number and
identical behavioral feature values.

| Validation population | Normal observations | Exact copies | Rate |
|---|---:|---:|---:|
| Original all-SIM dataset, 15 features | 40,866 | 38,544 | 94.32% |
| Updated all-SIM dataset, 16 features | 39,855 | 27,163 | 68.15% |
| Updated new-SIM dataset, 16 features | 12,364 | 0 | 0.00% |

The corrected primary population removes the
identified same-subscriber exact-copy overlap with
training.

The secondary all-SIM population still includes
substantial repeated normal behavior.

This comparison does not detect identical feature
vectors associated with different phone numbers.
It also does not independently establish the
absence of near-duplicate behavioral observations.

### 7.5 Previously Seen Fraudulent Observations

| Population | Validation | Test |
|---|---:|---:|
| All fraud observations | 855 | 555 |
| New fraud observations | 814 | 523 |
| Previously seen fraud observations | 41 | 32 |

Some fraudulent observations have phone numbers
that occur in the retained training dataset.

This establishes identifier overlap, not necessarily
identical fraudulent behavior or reuse of the same
physical SIM card.

The current membership flag correctly excludes
these observations from the primary new-SIM
evaluation population.

### 7.6 Validation/Test Subscriber Overlap

The audit identified:

- 4,942 unique phone numbers shared by validation
  and test.
- 1,517 shared phone numbers absent from training.

Therefore, the corrected protocol ensures
training-subscriber isolation for the primary
evaluation populations, but does not establish
complete three-way subscriber disjointness.

Validation and test remain isolated by run.

This limitation must be disclosed when interpreting
generalization results.

## 8. Internet Data-Volume Integrity

PR #26 introduces the data_volume feature.

It measures the total recorded size of a SIM's own
DATA records within its observation window.

DATA records are counted once rather than duplicated
through incoming and outgoing representations.

The number of DATA records is deliberately excluded
because an identified simulator rule assigns exactly
20 such records to fraudulent SIMs in two scenario
families.

### 8.1 Integrity Results

| Check | Train | Validation | Test |
|---|---|---|---|
| Feature exists | PASS | PASS | PASS |
| Numeric values | PASS | PASS | PASS |
| Finite values | PASS | PASS | PASS |
| Nonnegative values | PASS | PASS | PASS |
| Complete feature row sets | PASS | PASS | PASS |
| Nondecreasing cumulative volume | PASS | PASS | PASS |

Nonzero internet-volume feature rows:

- Training: 92,124
- Validation: 27,575

The automated feature tests additionally verify
that internet-volume aggregation:

- Uses the SIM's own DATA records.
- Counts each DATA record once.
- Excludes SMS records.
- Excludes records beyond the observation window.

These checks establish basic feature integrity.

They do not independently establish that internet
volume is free from simulator-specific behavioral
shortcuts or that the feature will generalize to
real telecommunications networks.

A controlled validation ablation using otherwise
identical training conditions would help isolate
the contribution of this feature.

## 9. Ground-Truth Verification

Processed labels were compared with the official
fraudulentUsers.txt files.

| Metric | Value |
|---|---:|
| Raw fraudulent SIM-run pairs | 5,300 |
| Represented fraudulent SIM-run pairs | 5,278 |
| Absent fraudulent SIM-run pairs | 22 |
| Missing ground-truth files | 0 |
| Incorrect processed label rows | 0 |
| Fraud coverage | 99.5849% |

### 9.1 Missing Fraud Investigation

| Simulation | Partition | Missing |
|---|---|---:|
| advanced_mobility/mobility_3%_150sims | Train | 2 |
| advanced_mobility/mobility_3%_200sims | Train | 8 |
| all_naive/all_naive_12%_200sims | Train | 1 |
| all_naive/all_naive_3%_150sims | Train | 7 |
| all_naive/all_naive_3%_200sims | Train | 4 |
| Total | | 22 |

All 22 absent fraudulent SIM-run pairs have no
activity in the extracted traces.

No unexpected feature extraction exclusions were
identified.

All absent fraudulent observations belong to the
current training partition.

The absence of observable activity represents a
dataset coverage limitation rather than evidence
of label leakage.

## 10. Observation Window Completeness

The dataset retains feature rows for incomplete
observation windows.

Each observation window begins at the SIM's first
observed activity.

The run end is determined from the final recorded
event within the capped simulation.

### 10.1 Overall Window Coverage

| Window | Complete | Incomplete | Completion rate |
|---|---:|---:|---:|
| 1h | 217,418 | 1,512 | 99.3094% |
| 6h | 192,840 | 26,090 | 88.0829% |
| 24h | 1 | 218,929 | 0.000457% |

### 10.2 Fraud Window Coverage

| Window | Represented fraud | Complete | Incomplete |
|---|---:|---:|---:|
| 1h | 5,278 | 5,271 | 7 |
| 6h | 5,278 | 5,179 | 99 |
| 24h | 5,278 | 0 | 5,278 |

### 10.3 Evaluation Methodology

The evaluation distinguishes between:

- Strict 1-hour detection.
- Strict 6-hour detection.
- Nominal 24-hour end-of-day classification.

Incomplete windows are excluded from strict
checkpoint eligibility.

Cumulative early detection preserves earlier
detections and accounts for censored observations.

Nominal 24-hour observations use the available
behavior through the capped simulation and must
not be described as complete individual 24-hour
observations.

The final recorded event may differ from the
actual simulator termination time.

## 11. Evaluation Populations

### 11.1 Validation Population

| Window | Population | Eligible SIMs | Fraud | Normal | Prevalence |
|---|---|---:|---:|---:|---:|
| 1h | All | 40,461 | 855 | 39,606 | 2.1131% |
| 1h | New | 13,116 | 814 | 12,302 | 6.2062% |
| 6h | All | 35,934 | 855 | 35,079 | 2.3794% |
| 6h | New | 11,708 | 814 | 10,894 | 6.9525% |
| EOD | All | 40,710 | 855 | 39,855 | 2.1002% |
| EOD | New | 13,178 | 814 | 12,364 | 6.1770% |

### 11.2 Test Population

| Window | Population | Eligible SIMs | Fraud | Normal | Prevalence |
|---|---|---:|---:|---:|---:|
| 1h | All | 40,440 | 555 | 39,885 | 1.3724% |
| 1h | New | 13,055 | 523 | 12,532 | 4.0061% |
| 6h | All | 35,884 | 555 | 35,329 | 1.5467% |
| 6h | New | 11,625 | 523 | 11,102 | 4.4989% |
| EOD | All | 40,700 | 555 | 40,145 | 1.3636% |
| EOD | New | 13,131 | 523 | 12,608 | 3.9829% |

### 11.3 Censored Observations

| Partition | Population | 1h censored | 6h censored |
|---|---|---:|---:|
| Validation | All | 249 | 4,776 |
| Validation | New | 62 | 1,470 |
| Test | All | 260 | 4,816 |
| Test | New | 76 | 1,506 |

No represented fraudulent validation or test
observations are censored at either the strict
1-hour or 6-hour checkpoints.

Fraud prevalence differs between evaluation
populations and partitions.

PR-AUC and precision should therefore be interpreted
with reference to the corresponding population
and prevalence.

## 12. Historical Test Exposure

The current test-run assignments were compared
against the original processed dataset.

| Original partition | Current test runs |
|---|---:|
| Training | 5 |
| Validation | 3 |
| Test | 0 |

### 12.1 Previously Assigned to Training

- advanced_mobility/mobility_12%_50sims
- advanced_social/social_3%_5sims
- advanced_traffic/traffic_3%_50sims
- all_advanced/advanced_12%_50sims
- all_advanced/advanced_3%_100sims

### 12.2 Previously Assigned to Validation

- advanced_social/social_12%_100sims
- advanced_traffic/traffic_12%_100sims
- all_naive/all_naive_12%_100sims

### 12.3 Interpretation

All eight current test simulations were previously
allocated to development partitions.

The corrected current dataset has no run overlap
between training, validation and test.

However, historical exposure prevents the current
test simulations from being described as completely
untouched throughout the entire project.

This finding concerns historical partition
allocation. It does not establish that the newly
retrained models used the current test observations
during fitting.

Model selection and threshold decisions should be
completed using the current training and validation
partitions before final test performance is
evaluated.

A genuinely independent external dataset would
provide stronger evidence of generalization.

## 13. Remaining Methodological Considerations

### 13.1 Internal Cross-Validation

Run-level grouping alone does not guarantee
subscriber isolation within training folds.

Where applicable, related simulation variants
should remain together and fold evaluation should
exclude subscribers present in the corresponding
fold's fitting data.

The H2 dataset audit does not certify every
individual model-training implementation.

### 13.2 Simulator-Specific Behavior

High validation performance may partly reflect
properties of the synthetic FraudZen environment.

Excluding explicit simulator rules reduces this
risk but does not eliminate it.

Real-network validation remains necessary before
making operational deployment claims.

### 13.3 Related Simulations

The audit verifies the repository's implemented
variant grouping.

Potential relationships outside that definition,
including different-duration versions of similarly
named scenarios, require further investigation.

### 13.4 Evaluation Budget

Top-10 precision measures the correctness of
the analyst's limited review slots.

It is distinct from cumulative threshold-based
fraud detection within six hours.

Both objectives should be evaluated and reported
separately.

## 14. Final Audit Results

| Result | Count |
|---|---:|
| Original integrity checks passed | 51 |
| Additional integrity checks passed | 27 |
| Total integrity checks passed | 78 |
| Failed integrity checks | 0 |
| Methodological warnings | 7 |

The seven warnings concern:

1. Incomplete nominal 24-hour observation windows.
2. Twenty-two absent ground-truth fraudulent SIMs.
3. Previously seen fraudulent validation observations.
4. Previously seen fraudulent test observations.
5. Shared validation/test subscriber identifiers.
6. Repeated normal all-SIM validation observations.
7. Historical test-run exposure.

These findings are documented limitations rather
than failed implemented integrity checks.

## 15. Reproducibility

Generate the processed datasets:

    python -m src.features.build_dataset --fraudzen-root "PATH_TO_FRAUDZEN_CDRS"

Run the complete automated test suite:

    python -m pytest -v

Run the original feature-leakage regression tests:

    python -m pytest tests/test_feature_leakage.py -v

Run the additional audit regression tests:

    python -m pytest tests/test_leakage_audit.py -v

Run the comprehensive dataset audit:

    python -m src.evaluation.leakage_audit --fraudzen-root "PATH_TO_FRAUDZEN_CDRS"

To include historical test exposure verification:

    python -m src.evaluation.leakage_audit --fraudzen-root "PATH_TO_FRAUDZEN_CDRS" --legacy-dir "PATH_TO_LEGACY_PROCESSED_DATA"

The legacy directory must contain the original
train, validation and test feature Parquet files.

Without a legacy dataset, historical exposure
verification is reported as unavailable.

The audit performs read-only dataset integrity
checks. It does not fit models, generate model
predictions, modify checkpoints or rewrite datasets.

Raw data, processed datasets and trained checkpoints
must remain outside the Git repository.

## 16. Repository References

- src/evaluation/leakage_audit.py
- tests/test_leakage_audit.py
- tests/test_feature_leakage.py
- tests/test_number_split.py
- tests/test_traffic_mobility.py
- src/data/split.py
- src/features/build_dataset.py
- src/features/build_features.py
- src/features/traffic_mobility.py
- src/models/baselines.py
- src/models/pipeline.py
- src/models/tree_models.py
- src/evaluation/early_detection.py

Relevant pull requests:

- PR #14: Explicit behavioral feature allowlist.
- PR #18: Balanced simulation-family splitting.
- PR #25: Subscriber isolation and new-SIM evaluation.
- PR #26: Internet data-volume feature.

## 17. Conclusion

The extended H2 leakage and dataset integrity audit
was completed on the corrected 16-feature FraudZen
dataset.

All 134 automated project tests and all 78
dataset-level integrity checks passed.

The original repeated-subscriber leakage problem
was independently reproduced and verified as
addressed for the primary new-SIM population.

The audit confirmed correct ground-truth labels,
run-level separation, subscriber membership flags,
feature allowlist enforcement, observation-window
metadata and basic internet-volume integrity.

Remaining subscriber overlap, historical test
exposure, dataset observability and synthetic-data
limitations are explicitly documented.

These results support proceeding with controlled
model evaluation, subject to the stated limitations.

Passing this audit does not guarantee the absence
of every possible source of leakage.

H2 is complete for the audited implementation and
dataset version and should be repeated following
material pipeline changes.

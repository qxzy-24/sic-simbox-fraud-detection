
# H2 - Data Leakage Audit

## 1. Audit Information

- Project: Voyager - AI Detection of SIM-Box Fraud
- Responsible member: Hamzah Shammout
- Role: Evaluation and Explainable AI Specialist
- Audit date: December 10, 2026
- Dataset: FraudZen
- Status: Completed for the audited dataset version
- Model pipeline reference: ac4324c

## 2. Objective

The objective of this audit is to identify potential data
leakage in the dataset preparation, feature extraction,
simulation splitting, preprocessing, and model evaluation
components of the Voyager project.

The audit consists of two stages:

1. Code-level leakage verification using automated tests.
2. Dataset-level verification using the complete processed
   FraudZen dataset.

The purpose is to ensure that model performance reflects
the ability to identify fraudulent SIM behavior rather than
access to ground-truth labels, future activity, or information
from held-out simulation runs.

## 3. Dataset Overview

The complete FraudZen dataset was processed using the
shared dataset generation pipeline.

Each feature row represents a unique combination of:

- Simulation run ID
- SIM ID
- Observation window

The nominal observation windows are 1, 6, and 24 hours.

### 3.1 Dataset Statistics

| Metric | Value |
|---|---:|
| Total simulation runs | 54 |
| Total feature rows | 828,915 |
| Unique SIM-run combinations | 276,305 |
| Ground-truth fraudulent SIM-run pairs | 5,300 |
| Represented fraudulent SIM-run pairs | 5,278 |
| Represented normal SIM-run pairs | 271,027 |
| Fraudulent SIM coverage | 99.5849% |
| Fraud prevalence | 1.91% |
| Approved model features | 15 |

### 3.2 Dataset Distribution

| Metric | Train | Validation | Test |
|---|---:|---:|---:|
| Simulation runs | 38 | 8 | 8 |
| Feature rows | 578,931 | 124,428 | 125,556 |
| SIM-run combinations | 192,977 | 41,476 | 41,852 |
| Represented fraudulent SIMs | 3,675 | 610 | 993 |
| Represented normal SIMs | 189,302 | 40,866 | 40,859 |
| Fraud prevalence | 1.90% | 1.47% | 2.37% |

Complete simulation runs are assigned to individual
dataset splits rather than randomly splitting individual
SIM-window rows.

## 4. Code-Level Leakage Audit

Automated leakage tests are implemented in:

    tests/test_feature_leakage.py

### 4.1 Automated Test Results

| Test | Result |
|---|---|
| Features do not depend on fraud labels | PASS |
| Future calls do not change earlier features | PASS |
| Records at the observation cutoff are excluded | PASS |
| Features are isolated between simulation runs | PASS |
| Model excludes identifiers and ground truth | PASS |
| Preprocessing learns only from training data | PASS |
| Model excludes additional label metadata | PASS |

All seven leakage tests pass following the introduction
of the explicit feature allowlist.

### 4.2 Label Leakage

Feature construction was tested by modifying the original
fraud labels while keeping behavioral records unchanged.

The resulting feature values remained identical.

The generated behavioral features do not directly depend
on the fraud labels in the tested scenarios.

Ground-truth labels are attached after feature construction
in the shared dataset generation pipeline.

Result: PASS.

### 4.3 Temporal Leakage

Additional future call records were introduced into
controlled test scenarios.

The earlier observation-window features remained unchanged.

Records occurring exactly at the observation cutoff were
also verified to be excluded from that window.

Result: PASS.

### 4.4 Simulation Isolation

Records from another simulation run were introduced using
the same SIM identifier.

The original simulation's feature values remained unchanged.

This confirms that the tested feature calculations are
isolated by simulation run rather than SIM ID alone.

Result: PASS.

### 4.5 Preprocessing Leakage

The shared model pipeline was tested using controlled
training and validation datasets with substantially
different numerical values.

The imputer's learned medians and the scaler's learned
means matched the expected training-only statistics.

Validation data did not influence the fitted preprocessing
parameters in this test.

The shared pipeline also reserves test evaluation for an
explicitly requested evaluation run.

Result: PASS.

### 4.6 Metadata Leakage

The original automatic feature-selection implementation
accepted unexpected numeric columns unless explicitly
excluded.

This introduced a potential leakage risk if new numeric
metadata columns were added, such as:

- y_true
- fraud_strategy_code
- y_score

An automated expected-failure test was initially added
to document this weakness.

Following the dataset audit, an explicit allowlist of
15 approved behavioral features was introduced in
src/models/baselines.py through PR #14.

The previously expected-failure test now passes.

Result: RESOLVED.

## 5. Approved Model Features

The following 15 behavioral features were verified
and approved for automatic model feature selection.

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

### Graph Features

- out_contacts
- in_contacts
- contacts
- callback_share

Two redundant features were excluded from model inputs:

- unique_callees: duplicates out_contacts
- unique_callers: duplicates in_contacts

Identifiers, ground-truth labels, split assignments,
observation metadata, and evaluation scores are not
included in the approved feature allowlist.

## 6. Dataset-Level Leakage Audit

The complete generated dataset was inspected using:

    data/processed/train_features.parquet
    data/processed/validation_features.parquet
    data/processed/test_features.parquet

### 6.1 Structural Verification

| Audit Check | Result |
|---|---:|
| Missing simulation runs | 0 |
| Unexpected simulation runs | 0 |
| Duplicate SIM-window rows | 0 |
| Incorrect split assignments | 0 |
| Invalid fraud labels | 0 |
| Inconsistent SIM labels across windows | 0 |
| Missing ground-truth files | 0 |
| Ground-truth label mismatches | 0 |
| Forbidden selected model features | 0 |
| Missing observation metadata | 0 |

All 828,915 feature rows were included in the
structural dataset audit.

### 6.2 Split Isolation

| Split Comparison | Overlapping Runs |
|---|---:|
| Train vs. Validation | 0 |
| Train vs. Test | 0 |
| Validation vs. Test | 0 |

No direct simulation run overlap was identified.

The generated split assignments also matched those
produced by the shared simulation splitting function.

Related simulation variants inspected during the audit
were assigned to the same dataset split.

### 6.3 Ground-Truth Verification

Processed fraud labels were compared against the
corresponding fraudulentUsers.txt files using the
project's normalized SIM identifiers.

Results:

- Original simulation runs: 54
- Processed simulation runs: 54
- Missing label files: 0
- Incorrect fraud label rows: 0
- Ground-truth fraudulent SIM-run pairs: 5,300
- Represented fraudulent SIM-run pairs: 5,278
- Absent fraudulent SIM-run pairs: 22

All existing feature rows matched the ground-truth
labels according to the project's label parser.

## 7. Missing Fraudulent SIM Investigation

A total of 22 ground-truth fraudulent SIM-run pairs
were absent from the processed dataset.

The affected simulation traces were inspected using
the existing extraction pipeline, considering activity
in both caller and callee roles.

### 7.1 Missing SIMs by Simulation

| Simulation | Split | Missing |
|---|---|---:|
| advanced_mobility/mobility_3%_150sims | Train | 2 |
| advanced_mobility/mobility_3%_200sims | Train | 8 |
| all_naive/all_naive_12%_200sims | Train | 1 |
| all_naive/all_naive_3%_150sims | Test | 7 |
| all_naive/all_naive_3%_200sims | Train | 4 |
| Total | | 22 |

### 7.2 Investigation Results

| Possible Reason | Count |
|---|---:|
| No activity in extracted trace | 22 |
| Invalid activity timestamps | 0 |
| Activity outside the observation cap | 0 |
| Excluded by local operator filtering | 0 |
| Unexpected feature extraction exclusion | 0 |

All 22 absent fraudulent SIMs had no activity in
the extracted CDR traces.

No unexpected feature extraction exclusions were
identified by this investigation.

Fraudulent SIM coverage:

    5278 / 5300 * 100 = 99.5849%

This represents a dataset observability limitation
rather than evidence of data leakage.

The seven absent fraudulent SIMs in the test split
must be considered when reporting detection coverage
relative to the full ground-truth fraud population.

## 8. Observation Window Completeness

The dataset retains feature rows for incomplete
observation windows.

Each SIM's observation window starts at its first
observed activity, including incoming and outgoing
records, SMS, voice calls, and data activity.

Because simulations are capped at 24 hours, SIMs
that first appear later in the simulation generally
cannot receive a complete individual 24-hour window.

### 8.1 Complete Windows Across All Splits

| Window | Complete | Incomplete | Completion Rate |
|---|---:|---:|---:|
| 1h | 274,512 | 1,793 | 99.35% |
| 6h | 243,453 | 32,852 | 88.11% |
| 24h | 1 | 276,304 | 0.00036% |

### 8.2 Fraudulent SIM Window Completeness

| Window | Represented Fraud | Complete | Incomplete |
|---|---:|---:|---:|
| 1h | 5,278 | 5,271 | 7 |
| 6h | 5,278 | 5,179 | 99 |
| 24h | 5,278 | 0 | 5,278 |

### 8.3 Methodological Decision

The observation-window issue is addressed by
distinguishing strict early detection from
end-of-day classification.

- 1h: Strict early-detection checkpoint.
- 6h: Strict early-detection checkpoint.
- 24h: End-of-day assessment using available behavior.

Incomplete windows are excluded from strict checkpoint
evaluation rather than counted as missed detections.

The nominal 24h features must not be interpreted as
24 complete hours of activity for every SIM.

The current run_end metadata is based on the last
recorded event within the capped simulation. This may
differ from the actual simulator termination time.

This issue concerns experimental validity rather than
direct label leakage.

## 9. Held-Out Test Protection

The held-out test dataset was inspected for structural
integrity, label consistency, simulation isolation,
and observation coverage.

No model performance scores from the held-out test
dataset were used during this audit.

The shared model comparison pipeline uses training
data for fitting and grouped tuning, and validation
data for model comparison.

Final held-out model performance remains reserved
until model selection and threshold decisions
are finalized.

## 10. Remaining Considerations

Although no direct label or cross-run leakage was
identified in the performed checks, the following
considerations remain relevant.

### 10.1 Related Runs During Cross-Validation

Grouped cross-validation currently uses individual
simulation run identifiers.

Closely related simulation variants should also be
kept together within internal cross-validation folds
where applicable.

This would reduce the risk of optimistic tuning
results caused by similar simulation variants.

### 10.2 Scenario Distribution

The advanced scenario families in validation and
test use 12% configurations, while their 3%
configurations are assigned to training.

This distribution difference should be considered
when interpreting generalization and validation
performance.

### 10.3 Dataset Observability

The 22 ground-truth fraudulent SIMs absent from
the extracted traces cannot be evaluated using
the current behavioral features.

Detection rates among represented and eligible SIMs
should be distinguished from detection coverage
relative to the complete ground-truth population.

### 10.4 Future Pipeline Changes

The audit should be repeated when:

- New behavioral features are introduced.
- Dataset generation logic changes.
- Simulation splitting logic changes.
- Observation definitions change.
- Model input selection changes.
- The final model is selected.

The audit does not independently verify every raw
CDR line against the extraction parser, nor does it
guarantee the absence of all possible leakage.

## 11. Verification Results

The initial code-level leakage audit produced:

- 6 passed
- 1 expected failure

After the explicit feature allowlist was introduced:

- 7 leakage tests passed
- 0 failures
- 0 expected failures

The updated shared repository subsequently passed
all 52 automated tests in GitHub Actions.

Following the local early-detection update and
the addition of the local SHAP prototype tests,
the complete local test suite produced:

- 68 passed
- 0 failures
- 0 expected failures

The 68-test result includes local development
changes and should not be confused with the
52-test GitHub Actions result.

### Reproducible Dataset-Level Audit

The consolidated audit script in
src/evaluation/leakage_audit.py was successfully
executed against the complete processed FraudZen
dataset.

Results:

- 51 integrity checks passed.
- 0 integrity checks failed.
- 2 expected methodological warnings.
- 828,915 feature rows audited.
- 99.5849% fraudulent SIM coverage.

The audit additionally confirmed related simulation
variant isolation, consistent feature ordering,
strict feature allowlist enforcement, and observation
metadata consistency across all three dataset splits.

The two warnings concern incomplete nominal 24-hour
observation windows and the 22 fraudulent SIMs absent
from the extracted CDR traces.

No additional integrity problems were identified.

## 12. Reproducibility

Generate the official processed datasets:

    python -m src.features.build_dataset --fraudzen-root "PATH_TO_FRAUDZEN_CDRS"

Run the automated leakage tests:

    python -m pytest tests/test_feature_leakage.py -v

Run the complete project test suite:

    python -m pytest -v

Run the reproducible dataset-level leakage audit:

    python -m src.evaluation.leakage_audit --fraudzen-root "PATH_TO_FRAUDZEN_CDRS"

The audit script performs read-only integrity checks
and does not train models or evaluate held-out model
performance.

Raw datasets, processed datasets, and trained
checkpoints must remain outside the Git repository.

## 13. Conclusion

The H2 code-level and dataset-level leakage audit
was completed for the audited FraudZen dataset.

The checks found no evidence of direct label leakage,
cross-run leakage, incorrect label assignments,
or unintended metadata inclusion in the selected
model features.

The identified automatic feature-selection weakness
was resolved by introducing an explicit allowlist
of 15 audited behavioral features.

The observation-window completeness issue and the
22 unobservable fraudulent SIMs were identified
and documented as methodological and dataset
coverage limitations.

H2 is considered complete for the current audited
dataset and implementation, subject to reassessment
if the data preparation or model pipeline changes.

## 14. Repository References

- H2 leakage tests:
  tests/test_feature_leakage.py

- Simulation splitting:
  src/data/split.py

- Dataset generation:
  src/features/build_dataset.py

- Feature construction:
  src/features/build_features.py

- Approved feature allowlist:
  src/models/baselines.py

- Shared model pipeline:
  src/models/pipeline.py

- Model comparison and grouped tuning:
  src/models/tree_models.py

- Early-detection evaluation:
  src/evaluation/early_detection.py

- Feature allowlist and model comparison:
  Pull Request #14

- H2 test implementation:
  Commit 65ada7b

- Successful 52-test GitHub Actions run:
  https://github.com/qxzy-24/sic-simbox-fraud-detection/actions/runs/48631516905

from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.data.extract import load_config
from src.utils.io import load_dataframe

NON_FEATURE_COLS = {
    "run_id",
    "sim_id",
    "caller_id",
    "callee_id",
    "cell_id",
    "timestamp",
    "split",
    "is_fraud",
}

# Exact copies of out_contacts and in_contacts from the graph features (see notebooks/03_feature_selection.ipynb).
DROPPED_FEATURES = {
    "unique_callees",
    "unique_callers",
}


# Behavioral inputs verified in the H2 FraudZen leakage audit.
APPROVED_FEATURE_COLUMNS = frozenset({
    "call_count",
    "out_calls",
    "in_calls",
    "out_in_ratio",
    "total_duration_sec",
    "mean_duration_sec",
    "night_calls",
    "night_call_share",
    "mean_inter_call_sec",
    "unique_cells",
    "cell_switches",
    "out_contacts",
    "in_contacts",
    "contacts",
    "callback_share",
    "data_volume",
})


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Select approved numeric or boolean inputs in the feature table's order."""
    feature_cols = [
        column for column, dtype in df.dtypes.items()
        if column in APPROVED_FEATURE_COLUMNS
        and (pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype))
    ]
    if not feature_cols:
        raise ValueError("No approved numeric or boolean model features found in DataFrame.")
    return feature_cols


class RuleBasedClassifier(ClassifierMixin, BaseEstimator):
    """Rank SIMs by outgoing call rate, with a bonus for low reciprocity."""

    def __init__(self, window_hours: int = 24):
        self.window_hours = window_hours

    def feature_columns(self, df: pd.DataFrame) -> list[str]:
        columns = ["out_calls", "callback_share"]
        missing = [column for column in columns if column not in df.columns]
        if missing:
            raise ValueError(f"Missing required rule-based features: {missing}")
        return columns

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_columns(X)
        if self.window_hours <= 0:
            raise ValueError("window_hours must be positive for rule-based scoring.")
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        calls, callbacks = self.feature_columns(X)
        rate = X[calls].fillna(0).clip(lower=0).to_numpy(dtype=float) / self.window_hours
        volume = rate / (1.0 + rate)
        # An undefined callback share provides neutral evidence. Zero calls give zero risk.
        low_reciprocity = 1.0 - X[callbacks].fillna(0.5).clip(0, 1).to_numpy(dtype=float)
        score = volume * (0.7 + 0.3 * low_reciprocity)
        return np.column_stack((1.0 - score, score))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def log1p_nonnegative(X):
    """log(1 + x), with negative values treated as 0. Shrinks large counts and durations."""
    return np.log1p(np.clip(X, 0, None))


def build_baseline_pipeline(random_seed: int = 42, log_transform: bool = True) -> Pipeline:
    """Create a leak-free baseline classification pipeline.

    log_transform applies log(1 + x) before scaling. All features are counts, durations or
    shares, so none is negative. It raised validation PR-AUC at 24 h from 0.40 to 0.53
    (see notebooks/04_eda_pca.ipynb). It learns nothing from the data, so it cannot leak.
    """
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if log_transform:
        steps.append(("log", FunctionTransformer(log1p_nonnegative, feature_names_out="one-to-one")))
    steps += [
        ("scaler", StandardScaler()),
        (
            "model",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=random_seed,
            ),
        ),
    ]
    return Pipeline(steps=steps)


def evaluate_predictions(
    y_true: np.ndarray,
    y_score: np.ndarray,
    top_k: int = 10,
) -> dict[str, Any]:
    """Compute ROC-AUC, PR-AUC, and top-k alert budget metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)

    has_both_classes = np.unique(y_true_arr).size > 1
    roc_auc = float(roc_auc_score(y_true_arr, y_score_arr)) if has_both_classes else float("nan")
    pr_auc = float(average_precision_score(y_true_arr, y_score_arr)) if has_both_classes else float("nan")

    k = min(max(1, int(top_k)), len(y_true_arr))
    top_idx = np.argsort(-y_score_arr)[:k]
    y_pred_topk = np.zeros_like(y_true_arr)
    y_pred_topk[top_idx] = 1

    prec_at_k = float(precision_score(y_true_arr, y_pred_topk, zero_division=0))
    total_pos = int(y_true_arr.sum())
    hits_at_k = int(y_true_arr[top_idx].sum())
    rec_at_k = float(hits_at_k / total_pos) if total_pos > 0 else float("nan")

    return {
        "rows": int(len(y_true_arr)),
        "positives": total_pos,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        f"top_{k}_hits": hits_at_k,
        f"top_{k}_precision": prec_at_k,
        f"top_{k}_recall": rec_at_k,
    }


def run_baseline_experiment(
    config_path: Union[str, Path] = "configs/config.yaml",
    processed_dir: Optional[Union[str, Path]] = None,
    evaluate_test: bool = False,
) -> dict[str, Optional[dict[str, Any]]]:
    """Train on the saved train split and evaluate on validation by default."""
    cfg = load_config(config_path)
    seed = int(cfg.get("random_seed", 42))
    top_k = int(cfg.get("evaluation", {}).get("daily_alert_budget", 10))
    data_dir = Path(processed_dir) if processed_dir is not None else Path(cfg["paths"]["processed_data"])

    train_df = load_dataframe(data_dir / "train_features.parquet")
    val_df = load_dataframe(data_dir / "validation_features.parquet")

    feature_cols = get_feature_columns(train_df)

    X_train = train_df[feature_cols]
    y_train = train_df["is_fraud"].astype(int).to_numpy()

    X_val = val_df[feature_cols]
    y_val = val_df["is_fraud"].astype(int).to_numpy()

    pipe = build_baseline_pipeline(random_seed=seed)
    pipe.fit(X_train, y_train)

    val_scores = pipe.predict_proba(X_val)[:, 1]
    test_metrics = None
    if evaluate_test:
        test_df = load_dataframe(data_dir / "test_features.parquet")
        test_scores = pipe.predict_proba(test_df[feature_cols])[:, 1]
        test_metrics = evaluate_predictions(test_df["is_fraud"].to_numpy(), test_scores, top_k=top_k)

    return {
        "feature_count": {"count": len(feature_cols)},
        "validation": evaluate_predictions(y_val, val_scores, top_k=top_k),
        "test": test_metrics,
    }

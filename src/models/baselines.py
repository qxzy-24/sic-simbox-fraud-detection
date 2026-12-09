from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return numeric model feature columns excluding IDs, timestamps, split, target, and dropped features."""
    feature_cols: list[str] = []
    for col in df.columns:
        if col in NON_FEATURE_COLS or col in DROPPED_FEATURES:
            continue
        if pd.api.types.is_bool_dtype(df[col]) or pd.api.types.is_numeric_dtype(df[col]):
            feature_cols.append(col)
    if not feature_cols:
        raise ValueError("No numeric feature columns found in DataFrame.")
    return feature_cols


def build_baseline_pipeline(random_seed: int = 42) -> Pipeline:
    """Create a leak-free baseline classification pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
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
    )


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
) -> dict[str, dict[str, Any]]:
    """Train baseline on saved train split and evaluate on validation and test splits."""
    cfg = load_config(config_path)
    seed = int(cfg.get("random_seed", 42))
    top_k = int(cfg.get("evaluation", {}).get("daily_alert_budget", 10))
    data_dir = Path(processed_dir) if processed_dir is not None else Path(cfg["paths"]["processed_data"])

    train_df = load_dataframe(data_dir / "train_features.parquet")
    val_df = load_dataframe(data_dir / "validation_features.parquet")
    test_df = load_dataframe(data_dir / "test_features.parquet")

    feature_cols = get_feature_columns(train_df)

    X_train = train_df[feature_cols]
    y_train = train_df["is_fraud"].astype(int).to_numpy()

    X_val = val_df[feature_cols]
    y_val = val_df["is_fraud"].astype(int).to_numpy()

    X_test = test_df[feature_cols]
    y_test = test_df["is_fraud"].astype(int).to_numpy()

    pipe = build_baseline_pipeline(random_seed=seed)
    pipe.fit(X_train, y_train)

    val_scores = pipe.predict_proba(X_val)[:, 1]
    test_scores = pipe.predict_proba(X_test)[:, 1]

    return {
        "feature_count": {"count": len(feature_cols)},
        "validation": evaluate_predictions(y_val, val_scores, top_k=top_k),
        "test": evaluate_predictions(y_test, test_scores, top_k=top_k),
    }

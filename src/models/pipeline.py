from pathlib import Path
from typing import Any, Optional, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.extract import load_config
from src.models.baselines import evaluate_predictions, get_feature_columns
from src.utils.io import ensure_dir, load_dataframe


def build_model_pipeline(
    estimator: BaseEstimator,
    scale_numeric: bool = True,
) -> Pipeline:
    """Create a leak-free preprocessing + estimator pipeline."""
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps=steps)


def prepare_xy(
    df: pd.DataFrame,
    feature_cols: Optional[list[str]] = None,
    target_col: str = "is_fraud",
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Extract feature matrix X, integer target y, and ordered feature column names."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")
    cols = list(feature_cols) if feature_cols is not None else get_feature_columns(df)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing}")
    X = df[cols]
    y = df[target_col].astype(int).to_numpy()
    return X, y, cols


def predict_scores(
    pipeline: Pipeline,
    df: pd.DataFrame,
    feature_cols: Optional[list[str]] = None,
) -> np.ndarray:
    """Return continuous fraud risk scores in [0, 1] when predict_proba is available."""
    cols = list(feature_cols) if feature_cols is not None else get_feature_columns(df)
    X = df[cols]
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    if hasattr(pipeline, "decision_function"):
        return pipeline.decision_function(X)
    return pipeline.predict(X).astype(float)


def save_checkpoint(
    pipeline: Pipeline,
    feature_cols: list[str],
    path: Union[str, Path] = "models/checkpoints/final.joblib",
    metadata: Optional[dict[str, Any]] = None,
) -> Path:
    """Persist a trained pipeline, its expected feature columns, and optional metadata."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    bundle = {
        "pipeline": pipeline,
        "feature_cols": list(feature_cols),
        "metadata": metadata or {},
    }
    joblib.dump(bundle, out_path)
    return out_path


def load_checkpoint(
    path: Union[str, Path] = "models/checkpoints/final.joblib",
) -> dict[str, Any]:
    """Load a saved model checkpoint bundle from disk."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {in_path}")
    bundle = joblib.load(in_path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle or "feature_cols" not in bundle:
        raise ValueError(f"Invalid checkpoint format in {in_path}")
    return bundle


def train_and_evaluate(
    estimator: BaseEstimator,
    scale_numeric: bool = True,
    config_path: Union[str, Path] = "configs/config.yaml",
    processed_dir: Optional[Union[str, Path]] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Train an estimator on saved splits, evaluate on validation/test, and optionally save."""
    cfg = load_config(config_path)
    top_k = int(cfg.get("evaluation", {}).get("daily_alert_budget", 10))
    data_dir = Path(processed_dir) if processed_dir is not None else Path(cfg["paths"]["processed_data"])

    train_df = load_dataframe(data_dir / "train_features.parquet")
    val_df = load_dataframe(data_dir / "validation_features.parquet")
    test_df = load_dataframe(data_dir / "test_features.parquet")

    X_train, y_train, feature_cols = prepare_xy(train_df)
    _, y_val, _ = prepare_xy(val_df, feature_cols=feature_cols)
    _, y_test, _ = prepare_xy(test_df, feature_cols=feature_cols)

    pipe = build_model_pipeline(estimator, scale_numeric=scale_numeric)
    pipe.fit(X_train, y_train)

    val_scores = predict_scores(pipe, val_df, feature_cols=feature_cols)
    test_scores = predict_scores(pipe, test_df, feature_cols=feature_cols)

    saved_path: Optional[Path] = None
    if checkpoint_path is not None:
        saved_path = save_checkpoint(pipe, feature_cols, path=checkpoint_path, metadata=metadata)

    return {
        "pipeline": pipe,
        "feature_cols": feature_cols,
        "checkpoint_path": str(saved_path) if saved_path is not None else None,
        "validation": evaluate_predictions(y_val, val_scores, top_k=top_k),
        "test": evaluate_predictions(y_test, test_scores, top_k=top_k),
    }

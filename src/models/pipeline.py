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
from src.evaluation.metrics import (
    DEFAULT_THRESHOLD,
    evaluate_predictions as shared_evaluate_predictions,
)
from src.models.baselines import get_feature_columns
from src.utils.io import ensure_dir, load_dataframe

def select_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the approved behavioral features present in the table."""
    return get_feature_columns(df)


NEW_SIM_COLUMN = "seen_in_train"


def new_sims_only(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Rows whose phone number is not in the training data, or None if the table has no seen_in_train column."""
    if NEW_SIM_COLUMN not in df.columns:
        return None
    return df[~df[NEW_SIM_COLUMN].astype(bool)]


def filter_by_window(
    df: pd.DataFrame,
    window_hours: Optional[int] = None,
) -> pd.DataFrame:
    """Filter a per-SIM-window DataFrame to a single observation window when requested."""
    if window_hours is None or "window_hours" not in df.columns:
        return df
    filtered = df[df["window_hours"] == int(window_hours)].copy()
    if filtered.empty:
        raise ValueError(f"No rows found for window_hours={window_hours}.")
    return filtered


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
    cols = list(feature_cols) if feature_cols is not None else select_feature_columns(df)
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
    cols = list(feature_cols) if feature_cols is not None else select_feature_columns(df)
    X = df[cols]
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    if hasattr(pipeline, "decision_function"):
        return pipeline.decision_function(X)
    return pipeline.predict(X).astype(float)


def build_prediction_frame(
    df: pd.DataFrame,
    y_score: np.ndarray,
    model_name: str = "model",
    default_window_hours: int = 24,
) -> pd.DataFrame:
    """Build the prediction table expected by src.evaluation.metrics.evaluate_predictions."""
    if "is_fraud" not in df.columns:
        raise ValueError("Target column 'is_fraud' is required for evaluation.")
    return pd.DataFrame(
        {
            "model_name": model_name,
            "window_hours": df["window_hours"].to_numpy() if "window_hours" in df.columns else default_window_hours,
            "run_id": df["run_id"].astype(str).to_numpy() if "run_id" in df.columns else "run_0",
            "observation_day": df["observation_day"].to_numpy() if "observation_day" in df.columns else 1,
            "sim_id": df["sim_id"].astype(str).to_numpy() if "sim_id" in df.columns else df.index.astype(str).to_numpy(),
            "y_true": df["is_fraud"].astype(int).to_numpy(),
            "y_score": np.asarray(y_score, dtype=float),
        }
    )


def evaluate_with_shared_metrics(
    df: pd.DataFrame,
    y_score: np.ndarray,
    model_name: str = "model",
    daily_alert_budget: int = 10,
    threshold: float = DEFAULT_THRESHOLD,
    default_window_hours: int = 24,
) -> dict[str, Any]:
    """Score predictions using the shared per-run daily Top-K benchmark in metrics.py."""
    pred_df = build_prediction_frame(
        df,
        y_score=y_score,
        model_name=model_name,
        default_window_hours=default_window_hours,
    )
    summary, daily_details = shared_evaluate_predictions(
        pred_df,
        threshold=threshold,
        daily_alert_budget=daily_alert_budget,
    )
    metrics_dict = summary.iloc[0].to_dict() if len(summary) == 1 else {"summary": summary.to_dict(orient="records")}
    metrics_dict["daily_details"] = daily_details
    return metrics_dict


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
    model_name: str = "model",
    window_hours: Optional[int] = None,
    evaluate_test: bool = False,
    config_path: Union[str, Path] = "configs/config.yaml",
    processed_dir: Optional[Union[str, Path]] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Train on train split, evaluate on validation via metrics.py, and reserve test for final eval."""
    cfg = load_config(config_path)
    top_k = int(cfg.get("evaluation", {}).get("daily_alert_budget", 10))
    data_dir = Path(processed_dir) if processed_dir is not None else Path(cfg["paths"]["processed_data"])
    default_win = int(window_hours) if window_hours is not None else 24

    train_df = filter_by_window(load_dataframe(data_dir / "train_features.parquet"), window_hours=window_hours)
    val_df = filter_by_window(load_dataframe(data_dir / "validation_features.parquet"), window_hours=window_hours)

    X_train, y_train, feature_cols = prepare_xy(train_df)
    _, _, _ = prepare_xy(val_df, feature_cols=feature_cols)

    pipe = build_model_pipeline(estimator, scale_numeric=scale_numeric)
    pipe.fit(X_train, y_train)

    val_scores = predict_scores(pipe, val_df, feature_cols=feature_cols)
    val_metrics = evaluate_with_shared_metrics(
        val_df,
        val_scores,
        model_name=model_name,
        daily_alert_budget=top_k,
        default_window_hours=default_win,
    )

    def score_new_sims(frame: pd.DataFrame) -> Optional[dict[str, Any]]:
        new = new_sims_only(frame)
        if new is None or new.empty:
            return None
        return evaluate_with_shared_metrics(
            new,
            predict_scores(pipe, new, feature_cols=feature_cols),
            model_name=model_name,
            daily_alert_budget=top_k,
            default_window_hours=default_win,
        )

    val_new_metrics = score_new_sims(val_df)

    test_metrics: Optional[dict[str, Any]] = None
    test_new_metrics: Optional[dict[str, Any]] = None
    if evaluate_test:
        test_df = filter_by_window(load_dataframe(data_dir / "test_features.parquet"), window_hours=window_hours)
        prepare_xy(test_df, feature_cols=feature_cols)
        test_scores = predict_scores(pipe, test_df, feature_cols=feature_cols)
        test_metrics = evaluate_with_shared_metrics(
            test_df,
            test_scores,
            model_name=model_name,
            daily_alert_budget=top_k,
            default_window_hours=default_win,
        )
        test_new_metrics = score_new_sims(test_df)

    saved_path: Optional[Path] = None
    if checkpoint_path is not None:
        saved_path = save_checkpoint(pipe, feature_cols, path=checkpoint_path, metadata=metadata)

    return {
        "pipeline": pipe,
        "feature_cols": feature_cols,
        "checkpoint_path": str(saved_path) if saved_path is not None else None,
        "validation": val_metrics,
        "validation_new_sims": val_new_metrics,
        "test": test_metrics,
        "test_new_sims": test_new_metrics,
    }

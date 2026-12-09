import argparse
import json
from pathlib import Path
from typing import Any, Optional, Union

from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier

from src.data.extract import load_config
from src.models.pipeline import train_and_evaluate


def build_xgboost_estimator(
    random_seed: int = 42,
    n_estimators: int = 300,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    scale_pos_weight: float = 1.0,
    **kwargs: Any,
) -> BaseEstimator:
    """Create an XGBoost classifier configured for imbalanced tabular fraud detection."""
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError(
            "xgboost is required for build_xgboost_estimator. Install it with: pip install xgboost"
        ) from exc

    params: dict[str, Any] = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": scale_pos_weight,
        "eval_metric": "aucpr",
        "random_state": random_seed,
        "n_jobs": -1,
    }
    params.update(kwargs)
    return XGBClassifier(**params)


def build_catboost_estimator(
    random_seed: int = 42,
    iterations: int = 300,
    depth: int = 6,
    learning_rate: float = 0.05,
    auto_class_weights: Optional[str] = "Balanced",
    **kwargs: Any,
) -> BaseEstimator:
    """Create a CatBoost classifier configured for imbalanced tabular fraud detection."""
    try:
        from catboost import CatBoostClassifier
    except ImportError as exc:
        raise ImportError(
            "catboost is required for build_catboost_estimator. Install it with: pip install catboost"
        ) from exc

    params: dict[str, Any] = {
        "iterations": iterations,
        "depth": depth,
        "learning_rate": learning_rate,
        "auto_class_weights": auto_class_weights,
        "eval_metric": "PRAUC",
        "random_seed": random_seed,
        "verbose": 0,
    }
    params.update(kwargs)
    return CatBoostClassifier(**params)


def build_hist_gb_estimator(
    random_seed: int = 42,
    max_iter: int = 200,
    max_depth: Optional[int] = 6,
    learning_rate: float = 0.05,
    class_weight: Optional[str] = "balanced",
    **kwargs: Any,
) -> BaseEstimator:
    """Create a scikit-learn HistGradientBoostingClassifier (no extra packages required)."""
    params: dict[str, Any] = {
        "max_iter": max_iter,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "class_weight": class_weight,
        "random_state": random_seed,
    }
    params.update(kwargs)
    return HistGradientBoostingClassifier(**params)


def get_tree_estimator(
    model_name: str,
    random_seed: int = 42,
    **kwargs: Any,
) -> BaseEstimator:
    """Return a tree-based estimator by name: 'xgboost', 'catboost', or 'hist_gb'."""
    builders = {
        "xgboost": build_xgboost_estimator,
        "catboost": build_catboost_estimator,
        "hist_gb": build_hist_gb_estimator,
    }
    key = model_name.strip().lower()
    if key not in builders:
        raise ValueError(f"Unknown tree model '{model_name}'. Expected one of: {sorted(builders)}")
    return builders[key](random_seed=random_seed, **kwargs)


def run_tree_experiment(
    model_name: str = "xgboost",
    window_hours: Optional[int] = None,
    evaluate_test: bool = False,
    config_path: Union[str, Path] = "configs/config.yaml",
    processed_dir: Optional[Union[str, Path]] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
    **estimator_kwargs: Any,
) -> dict[str, Any]:
    """Train a tree model via the shared pipeline (no scaling needed for trees) and evaluate."""
    cfg = load_config(config_path)
    seed = int(cfg.get("random_seed", 42))
    estimator = get_tree_estimator(model_name, random_seed=seed, **estimator_kwargs)
    return train_and_evaluate(
        estimator=estimator,
        scale_numeric=False,
        model_name=model_name,
        window_hours=window_hours,
        evaluate_test=evaluate_test,
        config_path=config_path,
        processed_dir=processed_dir,
        checkpoint_path=checkpoint_path,
        metadata={"model_name": model_name, "random_seed": seed, "window_hours": window_hours},
    )


def _json_safe_metrics(metrics: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    if metrics is None:
        return None
    return {k: v for k, v in metrics.items() if k != "daily_details"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a tree model on processed splits.")
    parser.add_argument("--model", choices=["xgboost", "catboost", "hist_gb"], default="hist_gb")
    parser.add_argument("--window-hours", type=int, default=None)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    result = run_tree_experiment(
        model_name=args.model,
        window_hours=args.window_hours,
        evaluate_test=args.evaluate_test,
        config_path=args.config,
        processed_dir=args.processed_dir,
        checkpoint_path=args.checkpoint,
    )
    summary = {
        "model": args.model,
        "window_hours": args.window_hours,
        "feature_count": len(result["feature_cols"]),
        "checkpoint_path": result["checkpoint_path"],
        "validation": _json_safe_metrics(result["validation"]),
        "test": _json_safe_metrics(result["test"]),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

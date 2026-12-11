import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Optional, Union

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline

from src.data.extract import load_config
from src.models.baselines import RuleBasedClassifier, build_baseline_pipeline
from src.models.pipeline import (
    build_model_pipeline,
    evaluate_with_shared_metrics,
    filter_by_window,
    new_sims_only,
    predict_scores,
    prepare_xy,
    save_checkpoint,
    train_and_evaluate,
)
from src.utils.io import ensure_dir, load_dataframe

WINDOWS = (1, 6, 24)
TREE_GRIDS = {
    "hist_gb": {"model__max_depth": [4, 6]},
    "xgboost": {"model__max_depth": [4, 6]},
    "catboost": {"model__depth": [4, 6]},
}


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



def _fit_tree_search(
    train: pd.DataFrame,
    model_name: str,
    estimator: BaseEstimator,
    n_splits: int,
) -> tuple[GridSearchCV, list[str]]:
    if "run_id" not in train or train["run_id"].isna().any():
        raise ValueError("GroupKFold tuning requires a run_id for every training row.")
    groups = train["run_id"].astype(str).str.strip()
    if groups.eq("").any():
        raise ValueError("GroupKFold tuning requires a nonempty run_id for every training row.")
    if not 2 <= n_splits <= groups.nunique():
        raise ValueError(f"GroupKFold requires 2 to {groups.nunique()} folds for these training runs.")
    X, y, columns = prepare_xy(train)
    search = GridSearchCV(
        build_model_pipeline(estimator, scale_numeric=False),
        TREE_GRIDS[model_name],
        scoring="average_precision",
        cv=GroupKFold(n_splits=n_splits),
        error_score="raise",
    )
    search.fit(X, y, groups=groups)
    return search, columns


def tune_tree_model(
    model_name: str = "hist_gb",
    window_hours: int = 24,
    n_splits: int = 3,
    config_path: Union[str, Path] = "configs/config.yaml",
    processed_dir: Optional[Union[str, Path]] = None,
) -> tuple[GridSearchCV, list[str]]:
    """Tune a tree on training runs and return the refitted search and feature names."""
    cfg = load_config(config_path)
    data_dir = Path(processed_dir) if processed_dir is not None else Path(cfg["paths"]["processed_data"])
    model_name = model_name.strip().lower()
    estimator = get_tree_estimator(model_name, random_seed=int(cfg.get("random_seed", 42)))
    train = filter_by_window(load_dataframe(data_dir / "train_features.parquet"), window_hours)
    return _fit_tree_search(train, model_name, estimator, n_splits)


def run_model_comparison(
    config_path: Union[str, Path] = "configs/config.yaml",
    processed_dir: Optional[Union[str, Path]] = None,
    checkpoint_path: Union[str, Path] = "models/checkpoints/final.joblib",
    n_splits: int = 3,
) -> pd.DataFrame:
    """Compare validation PR-AUC and save the winner, using Top-K precision and then shorter windows to break ties."""
    cfg = load_config(config_path)
    seed = int(cfg.get("random_seed", 42))
    top_k = int(cfg.get("evaluation", {}).get("daily_alert_budget", 10))
    data_dir = Path(processed_dir) if processed_dir is not None else Path(cfg["paths"]["processed_data"])
    train = load_dataframe(data_dir / "train_features.parquet")
    validation = load_dataframe(data_dir / "validation_features.parquet")
    for split, frame in (("train", train), ("validation", validation)):
        if "window_hours" not in frame:
            raise ValueError(f"The {split} features must include window_hours for model comparison.")

    trees = {}
    for name in TREE_GRIDS:
        try:
            trees[name] = get_tree_estimator(name, random_seed=seed)
        except ImportError as error:
            print(f"Skipping {name}: {error}")

    models: dict[tuple[int, str], tuple[Pipeline, list[str]]] = {}
    rows = []
    for hours in WINDOWS:
        train_window = filter_by_window(train, hours)
        val_window = filter_by_window(validation, hours)
        X, y, columns = prepare_xy(train_window)
        rule = RuleBasedClassifier(window_hours=hours)
        rule_columns = rule.feature_columns(train_window)
        candidates = {
            "logreg": (build_baseline_pipeline(seed).fit(X, y), columns, None, None),
            "rule_based": (Pipeline([("model", rule)]).fit(train_window[rule_columns]), rule_columns, None, None),
        }
        for name, estimator in trees.items():
            search, tree_columns = _fit_tree_search(train_window, name, estimator, n_splits)
            candidates[name] = (search.best_estimator_, tree_columns, search.best_score_, search.best_params_)

        for name, (model, features, cv_score, params) in candidates.items():
            prepare_xy(val_window, feature_cols=features)
            metrics = evaluate_with_shared_metrics(
                val_window,
                predict_scores(model, val_window, feature_cols=features),
                model_name=name,
                daily_alert_budget=top_k,
                default_window_hours=hours,
            )
            row = {
                "window_hours": hours,
                "model_name": name,
                "pr_auc": metrics["pr_auc"],
                "roc_auc": metrics["roc_auc"],
                "precision_at_budget": metrics["precision_at_budget"],
                "cv_pr_auc": cv_score,
                "best_params": params,
            }
            new_sims = new_sims_only(val_window)
            if new_sims is not None and not new_sims.empty:
                new_metrics = evaluate_with_shared_metrics(
                    new_sims,
                    predict_scores(model, new_sims, feature_cols=features),
                    model_name=name,
                    daily_alert_budget=top_k,
                    default_window_hours=hours,
                )
                row["pr_auc_new_sims"] = new_metrics["pr_auc"]
                row["precision_at_budget_new_sims"] = new_metrics["precision_at_budget"]
            rows.append(row)
            models[hours, name] = (model, features)

    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    # Choose on SIMs the model has never seen when the files mark them (see keep_normal_numbers_apart).
    suffix = "_new_sims" if "pr_auc_new_sims" in summary.columns else ""
    ranked = summary.dropna(subset=[f"pr_auc{suffix}"]).sort_values(
        [f"pr_auc{suffix}", f"precision_at_budget{suffix}", "window_hours"], ascending=[False, False, True]
    )
    if ranked.empty:
        raise ValueError("Cannot select a model because every validation PR-AUC is undefined.")
    winner = ranked.iloc[0]
    hours, name = int(winner["window_hours"]), winner["model_name"]
    model, features = models[hours, name]
    path = Path(checkpoint_path)
    ensure_dir(path.parent)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = save_checkpoint(model, features, Path(directory) / path.name, metadata={
            "model_name": name,
            "window_hours": hours,
            "random_seed": seed,
            "best_params": winner["best_params"],
        })
        staged.replace(path)
    print(f"Saved {name} ({hours}h) to {path}")
    return summary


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
    parser.add_argument("--compare", action="store_true", help="Compare models across all validation windows.")
    parser.add_argument("--cv-splits", type=int, default=3, help="Number of training-run folds in comparison mode.")
    args = parser.parse_args()
    if args.compare:
        if args.evaluate_test or args.window_hours is not None:
            parser.error("--compare uses validation only and automatically evaluates all three windows.")
        run_model_comparison(
            config_path=args.config,
            processed_dir=args.processed_dir,
            checkpoint_path=args.checkpoint or "models/checkpoints/final.joblib",
            n_splits=args.cv_splits,
        )
        return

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

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.models.pipeline import (
    build_model_pipeline,
    load_checkpoint,
    predict_scores,
    prepare_xy,
    save_checkpoint,
    train_and_evaluate,
)
from src.models.tree_models import get_tree_estimator, run_tree_experiment
from src.utils.io import save_dataframe


def _make_sample_df(n_rows: int = 20, seed: int = 42, window_hours: int = 24) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = np.array([0] * (n_rows - 4) + [1] * 4)
    rng.shuffle(labels)
    return pd.DataFrame(
        {
            "run_id": ["run_1"] * n_rows,
            "sim_id": [f"sim_{i}" for i in range(n_rows)],
            "window_hours": [window_hours] * n_rows,
            "call_count_1h": np.where(labels == 1, rng.integers(30, 80, n_rows), rng.integers(1, 10, n_rows)).astype(float),
            "mean_duration_1h": np.where(labels == 1, rng.uniform(5, 15, n_rows), rng.uniform(30, 120, n_rows)),
            "is_fraud": labels,
        }
    )


def test_build_model_pipeline_handles_nans_and_predicts_scores():
    df = _make_sample_df(20, seed=1)
    df.loc[0, "call_count_1h"] = np.nan

    X, y, cols = prepare_xy(df)
    assert cols == ["call_count_1h", "mean_duration_1h"]
    pipe = build_model_pipeline(LogisticRegression(random_state=42), scale_numeric=True)
    pipe.fit(X, y)

    scores = predict_scores(pipe, df, feature_cols=cols)
    assert scores.shape == (20,)
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_checkpoint_roundtrip_preserves_predictions(tmp_path):
    df = _make_sample_df(20, seed=2)
    X, y, cols = prepare_xy(df)

    pipe = build_model_pipeline(LogisticRegression(random_state=42), scale_numeric=False)
    pipe.fit(X, y)
    expected_scores = predict_scores(pipe, df, feature_cols=cols)

    ckpt_path = tmp_path / "final.joblib"
    save_checkpoint(pipe, cols, path=ckpt_path, metadata={"model_name": "logreg"})
    bundle = load_checkpoint(ckpt_path)

    loaded_scores = predict_scores(bundle["pipeline"], df, feature_cols=bundle["feature_cols"])
    assert bundle["feature_cols"] == cols
    assert bundle["metadata"] == {"model_name": "logreg"}
    assert np.allclose(expected_scores, loaded_scores)


def test_train_and_evaluate_defaults_to_validation_only_and_uses_shared_metrics(tmp_path):
    processed = tmp_path / "processed"
    train_multi = pd.concat([_make_sample_df(30, seed=10, window_hours=1), _make_sample_df(30, seed=10, window_hours=24)], ignore_index=True)
    val_multi = pd.concat([_make_sample_df(20, seed=11, window_hours=1), _make_sample_df(20, seed=11, window_hours=24)], ignore_index=True)
    save_dataframe(train_multi, processed / "train_features.parquet")
    save_dataframe(val_multi, processed / "validation_features.parquet")

    ckpt_path = tmp_path / "checkpoints" / "final.joblib"
    result = train_and_evaluate(
        estimator=LogisticRegression(max_iter=500, random_state=42),
        scale_numeric=True,
        model_name="baseline_logreg",
        window_hours=24,
        processed_dir=processed,
        checkpoint_path=ckpt_path,
        metadata={"model_name": "baseline_logreg"},
    )

    assert ckpt_path.exists()
    assert result["feature_cols"] == ["call_count_1h", "mean_duration_1h"]
    assert result["test"] is None
    assert "precision_at_budget" in result["validation"]
    assert "daily_details" in result["validation"]
    assert 0.0 <= result["validation"]["roc_auc"] <= 1.0
    assert 0.0 <= result["validation"]["pr_auc"] <= 1.0


def test_run_tree_experiment_hist_gb_with_test_eval(tmp_path):
    processed = tmp_path / "processed"
    save_dataframe(_make_sample_df(30, seed=20), processed / "train_features.parquet")
    save_dataframe(_make_sample_df(20, seed=21), processed / "validation_features.parquet")
    save_dataframe(_make_sample_df(20, seed=22), processed / "test_features.parquet")

    ckpt_path = tmp_path / "checkpoints" / "hist_gb.joblib"
    result = run_tree_experiment(
        model_name="hist_gb",
        window_hours=24,
        evaluate_test=True,
        processed_dir=processed,
        checkpoint_path=ckpt_path,
        max_iter=20,
    )

    assert ckpt_path.exists()
    bundle = load_checkpoint(ckpt_path)
    assert bundle["metadata"]["model_name"] == "hist_gb"
    assert 0.0 <= result["validation"]["roc_auc"] <= 1.0
    assert 0.0 <= result["test"]["pr_auc"] <= 1.0


def test_get_tree_estimator_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unknown tree model"):
        get_tree_estimator("unknown_model")

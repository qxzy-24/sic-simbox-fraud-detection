import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.models import tree_models
from src.models.baselines import RuleBasedClassifier, run_baseline_experiment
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
            "call_count": np.where(labels == 1, rng.integers(30, 80, n_rows), rng.integers(1, 10, n_rows)).astype(float),
            "mean_duration_sec": np.where(labels == 1, rng.uniform(5, 15, n_rows), rng.uniform(30, 120, n_rows)),
            "is_fraud": labels,
        }
    )


def test_build_model_pipeline_handles_nans_and_predicts_scores():
    df = _make_sample_df(20, seed=1)
    df.loc[0, "call_count"] = np.nan

    X, y, cols = prepare_xy(df)
    assert cols == ["call_count", "mean_duration_sec"]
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
    assert result["feature_cols"] == ["call_count", "mean_duration_sec"]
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


def test_rule_based_scores_call_rate_and_reciprocity(tmp_path):
    features = pd.DataFrame({
        "callback_share": [0.0, 1.0, 0.0, np.nan],
        "out_calls": [12, 12, 6, 0],
    })
    rule = RuleBasedClassifier(window_hours=6)
    columns = rule.feature_columns(features)
    model = tree_models.Pipeline([("model", rule)]).fit(features[columns])
    scores = predict_scores(model, features, feature_cols=columns)
    assert scores[0] > scores[1]
    assert scores[0] > scores[2] > scores[3] == 0.0
    assert np.all((0.0 <= scores) & (scores <= 1.0))
    equivalent = RuleBasedClassifier(window_hours=24).fit(features)
    np.testing.assert_allclose(equivalent.predict_proba(features.assign(out_calls=features.out_calls * 4))[:, 1], scores)

    path = save_checkpoint(model, columns, path=tmp_path / "rule.joblib")
    bundle = load_checkpoint(path)
    np.testing.assert_allclose(predict_scores(bundle["pipeline"], features, bundle["feature_cols"]), scores)
    with pytest.raises(ValueError, match="Missing required rule-based features.*callback_share"):
        rule.fit(features.drop(columns="callback_share"))


def _grouped_training(windows=(24,)):
    return pd.concat([
        _make_sample_df(seed=run, window_hours=hours).assign(
            run_id=f"run_{run}",
            out_calls=lambda data: data["call_count"],
            callback_share=lambda data: 1.0 - data["is_fraud"],
        )
        for hours in windows
        for run in range(4)
    ], ignore_index=True)


def test_tree_tuning_groups_training_runs_and_reads_only_train(tmp_path, monkeypatch):
    train = _grouped_training(windows=(1, 24))
    train.loc[train["window_hours"] == 1, "run_id"] = "other_window"
    save_dataframe(train, tmp_path / "train_features.parquet")
    real_load = tree_models.load_dataframe
    real_cv = tree_models.GroupKFold
    held_out_runs = []

    def load_training_only(path):
        assert path.name == "train_features.parquet"
        return real_load(path)

    class CheckingGroupKFold(real_cv):
        def split(self, X, y=None, groups=None):
            ids = np.asarray(groups)
            for fit, holdout in super().split(X, y, groups):
                held_out = set(ids[holdout])
                assert set(ids[fit]).isdisjoint(held_out)
                held_out_runs.extend(held_out)
                yield fit, holdout

    monkeypatch.setattr(tree_models, "load_dataframe", load_training_only)
    monkeypatch.setattr(tree_models, "GroupKFold", CheckingGroupKFold)
    search, columns = tree_models.tune_tree_model(window_hours=24, n_splits=2, processed_dir=tmp_path)

    assert sorted(held_out_runs) == [f"run_{i}" for i in range(4)]
    assert "run_id" not in columns and "window_hours" not in columns
    assert search.scoring == "average_precision"
    assert 0.0 <= search.best_score_ <= 1.0


def test_comparison_uses_validation_only_and_saves_best_model(tmp_path, monkeypatch, capsys):
    data = _grouped_training(windows=(1, 6, 24))
    save_dataframe(data, tmp_path / "train_features.parquet")
    save_dataframe(data.assign(run_id=lambda rows: "val_" + rows["run_id"]), tmp_path / "validation_features.parquet")
    real_load, real_estimator = tree_models.load_dataframe, tree_models.get_tree_estimator
    reads = []

    def load_development_split(path):
        reads.append(path.name)
        assert path.name != "test_features.parquet"
        return real_load(path)

    def get_installed_tree(name, **kwargs):
        if name != "hist_gb":
            raise ImportError(f"{name} is unavailable")
        return real_estimator(name, max_iter=5, **kwargs)

    monkeypatch.setattr(tree_models, "load_dataframe", load_development_split)
    monkeypatch.setattr(tree_models, "get_tree_estimator", get_installed_tree)
    path = tmp_path / "final.joblib"
    result = tree_models.run_model_comparison(processed_dir=tmp_path, checkpoint_path=path, n_splits=2)

    assert reads == ["train_features.parquet", "validation_features.parquet"]
    assert set(zip(result["window_hours"], result["model_name"])) == {
        (hours, model) for hours in (1, 6, 24) for model in ("logreg", "rule_based", "hist_gb")
    }
    assert "precision_at_budget" in capsys.readouterr().out
    bundle = load_checkpoint(path)
    meta = bundle["metadata"]
    winner = result.sort_values(["pr_auc", "precision_at_budget", "window_hours"], ascending=[False, False, True]).iloc[0]
    assert meta["model_name"] == winner["model_name"]
    assert meta["window_hours"] == winner["window_hours"]
    assert len(predict_scores(bundle["pipeline"], data, bundle["feature_cols"])) == len(data)
    assert run_baseline_experiment(processed_dir=tmp_path)["test"] is None

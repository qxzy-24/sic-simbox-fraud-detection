import numpy as np
import pandas as pd

from src.models.baselines import build_baseline_pipeline, log1p_nonnegative


def _data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"out_calls": rng.integers(0, 200, 60), "callback_share": rng.random(60)})
    X.loc[0, "callback_share"] = np.nan
    y = (X["out_calls"] > 100).astype(int)
    return X, y


def test_log_step_comes_before_scaling_and_keeps_feature_names():
    X, y = _data()
    pipe = build_baseline_pipeline().fit(X, y)
    assert [name for name, _ in pipe.steps] == ["imputer", "log", "scaler", "model"]
    assert list(pipe[:-1].get_feature_names_out()) == ["out_calls", "callback_share"]
    assert pipe.predict_proba(X).shape == (60, 2)


def test_log_transform_can_be_turned_off():
    pipe = build_baseline_pipeline(log_transform=False)
    assert [name for name, _ in pipe.steps] == ["imputer", "scaler", "model"]


def test_log1p_values():
    assert np.allclose(log1p_nonnegative(np.array([0.0, np.e - 1, -5.0])), [0.0, 1.0, 0.0])

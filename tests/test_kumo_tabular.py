
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.models.kumo_tabular import KumoTabularClassifier


class FakeTable:
    def __init__(self, df):
        self.df = df.reset_index(drop=True).copy()

    def __getitem__(self, column):
        """Allow access to a column by name, like a TableTensor."""
        return self.df[column].copy()

    def drop_columns(self, column):
        return FakeTable(self.df.drop(columns=[column]))

    def split(self, batch_size):
        for start in range(0, len(self.df), batch_size):
            yield FakeTable(
                self.df.iloc[start:start + batch_size]
            )



class FakePrediction:
    def __init__(self, rows):
        self.rows = rows

    def to_pandas(self):
        return pd.DataFrame({
            "0": np.full(self.rows, 0.70),
            "1": np.full(self.rows, 0.30),
        })


class FakeGenerator:
    def __init__(self, device):
        self.device = device

    def manual_seed(self, seed):
        return self


class FakeKumoModel:
    def __init__(self):
        self.fitted = False
        self.fit_features = None
        self.prediction_batches = []
        self.cleared = False

    def fit(self, x, y, **kwargs):
        self.fit_features = list(x.df.columns)
        self.fitted = True
        self.cleared = False

    def predict(self, query):
        if not self.fitted:
            raise RuntimeError("Model has no context.")

        self.prediction_batches.append(len(query.df))
        return FakePrediction(len(query.df))

    def clear(self):
        self.fitted = False
        self.cleared = True


@pytest.fixture
def fake_classifier(monkeypatch):
    """Create a classifier with mocked torch and SDM."""

    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(
        is_available=lambda: False
    )
    fake_torch.Generator = FakeGenerator
    fake_torch.inference_mode = nullcontext

    fake_model = FakeKumoModel()

    fake_sdm = ModuleType("sdm")

    fake_sdm.infer_stypes = lambda df, overrides: {
        col: overrides.get(col, "numerical")
        for col in df.columns
    }

    fake_sdm.TableTensor = SimpleNamespace(
        from_pandas=lambda df, stypes, device: FakeTable(df)
    )

    fake_sdm.models = SimpleNamespace(
        KumoTabular=lambda **kwargs: fake_model
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "sdm", fake_sdm)

    classifier = KumoTabularClassifier(
        size="small",
        device="cpu",
        num_estimators=1,
        estimator_batch_size=1,
        random_state=44,
    )

    return classifier, fake_model


# ---------------------------------------------------------
# Synthetic context and query fixtures
# ---------------------------------------------------------

@pytest.fixture
def context_data():
    """Create balanced synthetic training observations."""

    rows = []

    for i in range(20):
        rows.append({
            "run_id": f"run_{i // 5}",
            "sim_id": f"sim_{i}",
            "window_hours": 24,
            "split": "train",
            "is_fraud": i % 2,
            "call_count": i + 1,
            "mean_duration_sec": float(i + 10),
        })

    return pd.DataFrame(rows)


@pytest.fixture
def query_data():
    """Create unseen query rows without trusted labels."""

    rows = []

    for i in range(5):
        rows.append({
            "run_id": f"validation_run_{i // 3}",
            "sim_id": f"validation_sim_{i}",
            "window_hours": 24,
            "call_count": i + 5,
            "mean_duration_sec": float(i + 15),
        })

    return pd.DataFrame(rows)


FEATURES = [
    "call_count",
    "mean_duration_sec",
]


# ---------------------------------------------------------
# Tests
# ---------------------------------------------------------

def test_fit_context_and_predict_proba(
    fake_classifier,
    context_data,
    query_data,
):
    """Fit context and produce two-class probabilities."""

    classifier, fake_model = fake_classifier

    classifier.fit_context(
        context_data,
        feature_cols=FEATURES,
    )

    probabilities = classifier.predict_proba(query_data)

    assert probabilities.shape == (5, 2)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)

    summary = classifier.get_context_summary()

    assert summary["context_rows"] == 20
    assert summary["fraud_rows"] == 10
    assert summary["normal_rows"] == 10
    assert summary["feature_count"] == 2
    assert summary["window_hours"] == 24

    # IDs and labels must never reach Kumo as features.
    assert fake_model.fit_features == FEATURES
    assert "is_fraud" not in fake_model.fit_features
    assert "run_id" not in fake_model.fit_features
    assert "sim_id" not in fake_model.fit_features


def test_predict_scores_returns_positive_class(
    fake_classifier,
    context_data,
    query_data,
):
    """Return only the SIM-Box probability."""

    classifier, _ = fake_classifier

    classifier.fit_context(
        context_data,
        feature_cols=FEATURES,
    )

    scores = classifier.predict_scores(query_data)

    assert scores.shape == (5,)
    assert np.allclose(scores, 0.30)


def test_prediction_uses_batches(
    fake_classifier,
    context_data,
    query_data,
):
    """Query rows should be processed in batches."""

    classifier, fake_model = fake_classifier

    classifier.fit_context(
        context_data,
        feature_cols=FEATURES,
    )

    probabilities = classifier.predict_proba(
        query_data,
        batch_size=2,
    )

    assert probabilities.shape == (5, 2)
    assert fake_model.prediction_batches == [2, 2, 1]


def test_fit_rejects_validation_rows(
    fake_classifier,
    context_data,
):
    """Validation rows must not enter the context."""

    classifier, _ = fake_classifier

    invalid = context_data.copy()
    invalid.loc[0, "split"] = "validation"

    with pytest.raises(
        ValueError,
        match="training rows only",
    ):
        classifier.fit_context(
            invalid,
            feature_cols=FEATURES,
        )


def test_fit_rejects_duplicate_sim_observations(
    fake_classifier,
    context_data,
):
    """A SIM must not appear twice in the same run."""

    classifier, _ = fake_classifier

    invalid = pd.concat(
        [
            context_data,
            context_data.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate SIM observations",
    ):
        classifier.fit_context(
            invalid,
            feature_cols=FEATURES,
        )


def test_fit_rejects_mixed_windows(
    fake_classifier,
    context_data,
):
    """Each context must contain one observation window."""

    classifier, _ = fake_classifier

    invalid = context_data.copy()
    invalid.loc[0, "window_hours"] = 6

    with pytest.raises(
        ValueError,
        match="exactly one",
    ):
        classifier.fit_context(
            invalid,
            feature_cols=FEATURES,
        )


def test_fit_rejects_target_as_feature(
    fake_classifier,
    context_data,
):
    """Target labels must not be model input features."""

    classifier, _ = fake_classifier

    with pytest.raises(
        ValueError,
        match="cannot be used as model features",
    ):
        classifier.fit_context(
            context_data,
            feature_cols=FEATURES + ["is_fraud"],
        )


def test_predict_requires_fitted_model(
    fake_classifier,
    query_data,
):
    """Prediction must fail before context preparation."""

    classifier, _ = fake_classifier

    with pytest.raises(
        RuntimeError,
        match="fit_context",
    ):
        classifier.predict_proba(query_data)


def test_query_rejects_different_window(
    fake_classifier,
    context_data,
    query_data,
):
    """Query and context must use the same time window."""

    classifier, _ = fake_classifier

    classifier.fit_context(
        context_data,
        feature_cols=FEATURES,
    )

    invalid_query = query_data.copy()
    invalid_query["window_hours"] = 6

    with pytest.raises(
        ValueError,
        match="same observation window",
    ):
        classifier.predict_proba(invalid_query)


def test_query_target_label_is_ignored(
    fake_classifier,
    context_data,
    query_data,
):
    """Query labels must not be used for model prediction."""

    classifier, _ = fake_classifier

    classifier.fit_context(
        context_data,
        feature_cols=FEATURES,
    )

    query_with_labels = query_data.copy()
    query_with_labels["is_fraud"] = [999, 999, 999, 999, 999]

    probabilities = classifier.predict_proba(
        query_with_labels
    )

    assert probabilities.shape == (5, 2)


def test_clear_releases_context(
    fake_classifier,
    context_data,
):
    """Clear must release the active model context."""

    classifier, fake_model = fake_classifier

    classifier.fit_context(
        context_data,
        feature_cols=FEATURES,
    )

    classifier.clear()

    assert fake_model.cleared
    assert classifier.is_fitted_ is False

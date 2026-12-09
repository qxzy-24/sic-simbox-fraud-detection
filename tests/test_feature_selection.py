import pandas as pd

from src.models.baselines import DROPPED_FEATURES, get_feature_columns
from src.models.pipeline import select_feature_columns


def _features():
    return pd.DataFrame({
        "run_id": ["r"], "sim_id": ["s"], "window_hours": [24], "is_fraud": [0], "split": ["train"],
        "out_calls": [3], "out_contacts": [2], "in_contacts": [1], "unique_callees": [2], "unique_callers": [1],
    })


def test_models_leave_out_the_copied_features():
    for columns in (get_feature_columns(_features()), select_feature_columns(_features())):
        assert not DROPPED_FEATURES & set(columns)
        assert {"out_calls", "out_contacts", "in_contacts"} <= set(columns)


def test_dropped_features_are_only_the_copies():
    assert DROPPED_FEATURES == {"unique_callees", "unique_callers"}

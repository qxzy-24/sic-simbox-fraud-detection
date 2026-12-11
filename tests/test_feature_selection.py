import pandas as pd

from src.models.baselines import DROPPED_FEATURES, get_feature_columns
from src.models.pipeline import select_feature_columns


def test_models_select_only_the_audited_features():
    audited = [
        "call_count", "out_calls", "in_calls", "out_in_ratio", "total_duration_sec",
        "mean_duration_sec", "night_calls", "night_call_share", "mean_inter_call_sec",
        "unique_cells", "cell_switches", "out_contacts", "in_contacts", "contacts", "callback_share",
        "data_volume",
    ]
    df = pd.DataFrame({name: [1] for name in audited}).assign(
        run_id=1, sim_id=1, window_hours=24, observed_hours=22, is_window_complete=False,
        is_fraud=0, split="train", unique_callees=1, unique_callers=1,
    )
    assert get_feature_columns(df) == audited
    assert select_feature_columns(df) == audited


def test_dropped_features_are_only_the_copies():
    assert DROPPED_FEATURES == {"unique_callees", "unique_callers"}

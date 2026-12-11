import pandas as pd

from src.data.split import assign_number_splits, keep_normal_numbers_apart
from src.features.build_dataset import build_dataset
from src.models.pipeline import new_sims_only
from tests.test_build_dataset import _make_root


def test_number_split_is_fixed_and_follows_the_fractions():
    numbers = [f"2440050{i:04d}" for i in range(10000)]
    first = assign_number_splits(numbers, random_seed=44)
    assert first == assign_number_splits(list(reversed(numbers)), random_seed=44)
    shares = pd.Series(first).value_counts(normalize=True)
    assert abs(shares["train"] - 0.70) < 0.02
    assert abs(shares["validation"] - 0.15) < 0.02 and abs(shares["test"] - 0.15) < 0.02
    assert first != assign_number_splits(numbers, random_seed=45)


def test_normal_numbers_of_validation_stay_out_of_train():
    features = pd.DataFrame({
        "run_id": ["r1", "r1", "r1", "r2", "r2", "r2"],
        "split": ["train", "train", "train", "validation", "validation", "validation"],
        "sim_id": ["held", "kept", "card", "held", "kept", "card"],
        "is_fraud": [0, 0, 1, 0, 0, 1],
    })
    number_split = {"held": "validation", "kept": "train", "card": "test"}
    out = keep_normal_numbers_apart(features, number_split)

    train = out[out["split"] == "train"]
    assert set(train["sim_id"]) == {"kept", "card"}       # the SIM-box card stays in train
    validation = out[out["split"] == "validation"].set_index("sim_id")["seen_in_train"].to_dict()
    assert validation == {"held": False, "kept": True, "card": True}
    assert train["seen_in_train"].all()


def test_built_files_have_no_new_sim_that_is_also_in_train(tmp_path):
    root = _make_root(tmp_path)          # three runs with the same three numbers, like FraudZen
    saved = build_dataset(root, output_dir=tmp_path / "out")
    parts = {split: pd.read_parquet(path) for split, path in saved.items()}
    train_numbers = set(parts["train"]["sim_id"])
    for split in ("validation", "test"):
        part = parts[split]
        assert "seen_in_train" in part.columns
        assert not set(part.loc[~part["seen_in_train"], "sim_id"]) & train_numbers
        assert (part["seen_in_train"] == part["sim_id"].isin(train_numbers)).all()


def test_new_sims_only():
    frame = pd.DataFrame({"sim_id": ["a", "b"], "seen_in_train": [True, False]})
    assert new_sims_only(frame)["sim_id"].tolist() == ["b"]
    assert new_sims_only(frame.drop(columns="seen_in_train")) is None

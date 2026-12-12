

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


class KumoTabularClassifier:


    RESERVED_COLUMNS = {
    "run_id",
    "sim_id",
    "caller_id",
    "callee_id",
    "cell_id",
    "timestamp",
    "split",
    "window_hours",
    "observation_day",
    "observed_hours",
    "first_activity",
    "run_end",
    "is_window_complete",
    "is_fraud",
    "fraud_label",
    "seen_in_train",
}

    def __init__(
        self,
        size: str = "small",
        device: str | None = None,
        num_estimators: int = 1,
        estimator_batch_size: int = 1,
        random_state: int = 44,
    ) -> None:
        """Initialize the pretrained Kumo-Tabular model."""

        try:
            import torch
            import sdm

        except ImportError as exc:
            raise ImportError(
                "Kumo requires structured-data-models and PyTorch. "
                "Install them in the active environment."
            ) from exc

        if size not in {"small", "medium", "large"}:
            raise ValueError(
                "size must be 'small', 'medium', or 'large'."
            )

        if num_estimators < 1:
            raise ValueError(
                "num_estimators must be at least 1."
            )

        if estimator_batch_size < 1:
            raise ValueError(
                "estimator_batch_size must be at least 1."
            )

        self._torch = torch
        self._sdm = sdm

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but no CUDA GPU is available."
            )

        self.size = size
        self.num_estimators = num_estimators
        self.estimator_batch_size = estimator_batch_size
        self.random_state = random_state

        self.model = sdm.models.KumoTabular(
            task="classification",
            size=size,
            device=self.device,
        )

        self.feature_columns_: list[str] | None = None
        self.feature_stypes_: dict[str, Any] | None = None

        self.target_col_: str | None = None
        self.run_col_: str | None = None
        self.sim_col_: str | None = None
        self.window_col_: str | None = None
        self.window_hours_: int | None = None

        self.context_summary_: dict[str, Any] | None = None
        self.is_fitted_ = False

    # ---------------------------------------------------------
    # Feature selection and validation
    # ---------------------------------------------------------

    def _resolve_feature_columns(
        self,
        context_df: pd.DataFrame,
        feature_cols: Sequence[str] | None,
        target_col: str,
    ) -> list[str]:
        """
        Resolve model features using the project's shared rules.

        If feature_cols is not provided, use the existing
        select_feature_columns() function from pipeline.py.
        """

        if feature_cols is None:
            from src.models.pipeline import select_feature_columns

            columns = select_feature_columns(context_df)

        else:
            columns = list(feature_cols)

        if not columns:
            raise ValueError(
                "No model feature columns were selected."
            )

        if len(columns) != len(set(columns)):
            raise ValueError(
                "Feature columns contain duplicates."
            )

        missing = [
            col for col in columns
            if col not in context_df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing feature columns: {missing}"
            )

        forbidden = self.RESERVED_COLUMNS | {target_col}

        invalid = [
            col for col in columns
            if col in forbidden
        ]

        if invalid:
            raise ValueError(
                "Metadata or target columns cannot be used "
                f"as model features: {invalid}"
            )

        return columns

    @staticmethod
    def _validate_numeric_features(
        df: pd.DataFrame,
        feature_columns: Sequence[str],
        dataframe_name: str,
    ) -> None:
        """
        Verify that model inputs contain numerical columns only.

        Missing values are allowed because Kumo handles them natively.
        Infinite values are rejected.
        """

        non_numeric = [
            col
            for col in feature_columns
            if (
                not pd.api.types.is_numeric_dtype(df[col].dtype)
                or pd.api.types.is_bool_dtype(df[col].dtype)
            )
        ]

        if non_numeric:
            raise ValueError(
                f"{dataframe_name} contains non-numerical "
                f"features: {non_numeric}"
            )

        values = df.loc[:, feature_columns].to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )

        if np.isinf(values).any():
            raise ValueError(
                f"{dataframe_name} contains infinite feature values."
            )

    @staticmethod
    def _validate_unique_sim_observations(
        df: pd.DataFrame,
        run_col: str,
        sim_col: str,
        dataframe_name: str,
    ) -> None:
        """Validate SIM identifiers and prevent duplicate observations."""

        keys = df[[run_col, sim_col]].astype("string")

        for col in keys.columns:
            keys[col] = keys[col].str.strip()

        if keys.isna().any().any():
            raise ValueError(
                f"{dataframe_name} contains missing run_id or sim_id."
            )

        if (keys == "").any().any():
            raise ValueError(
                f"{dataframe_name} contains empty run_id or sim_id."
            )

        if keys.duplicated().any():
            raise ValueError(
                f"Duplicate SIM observations found in {dataframe_name}."
            )

    @staticmethod
    def _resolve_window(
        df: pd.DataFrame,
        window_col: str,
        dataframe_name: str,
    ) -> int:
        """Require a single valid positive integer observation window."""

        if window_col not in df.columns:
            raise ValueError(
                f"{dataframe_name} is missing '{window_col}'."
            )

        values = pd.to_numeric(
            df[window_col],
            errors="coerce",
        )

        if values.isna().any():
            raise ValueError(
                f"{dataframe_name} contains missing or invalid windows."
            )

        unique_windows = values.unique()

        if len(unique_windows) != 1:
            raise ValueError(
                f"{dataframe_name} must contain exactly one "
                "observation window."
            )

        value = float(unique_windows[0])

        if value <= 0 or not value.is_integer():
            raise ValueError(
                "Observation window must be a positive integer."
            )

        return int(value)

    # ---------------------------------------------------------
    # Fit context
    # ---------------------------------------------------------

    def fit_context(
        self,
        context_df: pd.DataFrame,
        feature_cols: Sequence[str] | None = None,
        target_col: str = "is_fraud",
        split_col: str = "split",
        run_col: str = "run_id",
        sim_col: str = "sim_id",
        window_col: str = "window_hours",
    ) -> "KumoTabularClassifier":
        """
        Prepare and cache labeled training context.

        Only training rows are accepted.

        The target is encoded as:
            0 = Normal SIM
            1 = SIM-Box
        """

        if context_df.empty:
            raise ValueError(
                "Context DataFrame is empty."
            )

        required_columns = [
            target_col,
            split_col,
            run_col,
            sim_col,
            window_col,
        ]

        missing = [
            col for col in required_columns
            if col not in context_df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required context columns: {missing}"
            )

        # Do not silently reuse an already cached context.
        if self.is_fitted_:
            self.clear()

        # 1. Enforce training-only context.
        split_values = (
            context_df[split_col]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        if (
            split_values.isna().any()
            or not split_values.eq("train").all()
        ):
            raise ValueError(
                "Kumo context must contain training rows only."
            )

        # 2. Prevent duplicate SIM observations.
        self._validate_unique_sim_observations(
            context_df,
            run_col,
            sim_col,
            "context",
        )

        # 3. Require one observation window per experiment.
        window_hours = self._resolve_window(
            context_df,
            window_col,
            "context",
        )

        # 4. Resolve model features.
        feature_columns = self._resolve_feature_columns(
            context_df,
            feature_cols,
            target_col,
        )

        self._validate_numeric_features(
            context_df,
            feature_columns,
            "Context",
        )

        # 5. Validate labels.
        labels = pd.to_numeric(
            context_df[target_col],
            errors="coerce",
        )

        if labels.isna().any():
            raise ValueError(
                "Context contains missing or invalid fraud labels."
            )

        if not labels.isin([0, 1]).all():
            raise ValueError(
                "Fraud labels must contain only 0 and 1."
            )

        labels = labels.astype("int64")

        if set(labels.unique()) != {0, 1}:
            raise ValueError(
                "Context must contain both Normal and SIM-Box examples."
            )

        # 6. Build model input table.
        # IDs and other metadata remain outside model features.
        model_df = context_df.loc[
            :, feature_columns
        ].copy()

        model_df[target_col] = labels.to_numpy()

        # 7. Explicitly declare semantic types.
        # Kumo Tabular expects numerical input features
        # and a categorical target for classification.
        overrides = {
            col: "numerical"
            for col in feature_columns
        }

        overrides[target_col] = "categorical"

        stypes = self._sdm.infer_stypes(
            model_df,
            overrides=overrides,
        )

        feature_stypes = {
            col: stypes[col]
            for col in feature_columns
        }

        # 8. Convert to TableTensor.
        context_table = self._sdm.TableTensor.from_pandas(
            df=model_df,
            stypes=stypes,
            device=self.device,
        )

        x_context = context_table.drop_columns(
            target_col
        )

        y_context = context_table[target_col]

        generator = self._torch.Generator(
            device=self.device
        ).manual_seed(self.random_state)

        # 9. Cache the labeled context.
        try:
            self.model.fit(
                x=x_context,
                y=y_context,
                num_estimators=self.num_estimators,
                estimator_batch_size=self.estimator_batch_size,
                generator=generator,
            )

        except Exception:
            try:
                self.model.clear()
            except Exception:
                pass

            raise

        # 10. Store metadata after successful fit.
        self.feature_columns_ = feature_columns
        self.feature_stypes_ = feature_stypes

        self.target_col_ = target_col
        self.run_col_ = run_col
        self.sim_col_ = sim_col
        self.window_col_ = window_col

        self.window_hours_ = window_hours
        self.is_fitted_ = True

        fraud_count = int(labels.sum())
        normal_count = int((labels == 0).sum())

        self.context_summary_ = {
            "context_rows": len(context_df),
            "fraud_rows": fraud_count,
            "normal_rows": normal_count,
            "fraud_share": (
                fraud_count / len(context_df)
            ),
            "feature_count": len(feature_columns),
            "feature_columns": list(feature_columns),
            "window_hours": window_hours,
            "num_estimators": self.num_estimators,
            "device": self.device,
            "random_state": self.random_state,
        }

        return self

    # ---------------------------------------------------------
    # Prediction
    # ---------------------------------------------------------

    def predict_proba(
        self,
        query_df: pd.DataFrame,
        batch_size: int = 1024,
    ) -> np.ndarray:
        """
        Return probabilities in [Normal, SIM-Box] order.

        Query target labels, if present, are ignored.
        """

        if not self.is_fitted_:
            raise RuntimeError(
                "Call fit_context() before predict_proba()."
            )

        if batch_size < 1:
            raise ValueError(
                "batch_size must be a positive integer."
            )

        if query_df.empty:
            return np.empty(
                (0, 2),
                dtype=np.float32,
            )

        assert self.feature_columns_ is not None
        assert self.feature_stypes_ is not None

        # 1. Validate query features.
        missing = [
            col for col in self.feature_columns_
            if col not in query_df.columns
        ]

        if missing:
            raise ValueError(
                f"Query is missing model features: {missing}"
            )

        self._validate_numeric_features(
            query_df,
            self.feature_columns_,
            "Query",
        )

        # 2. Enforce the same observation window.
        if self.window_hours_ is not None:
            if self.window_col_ not in query_df.columns:
                raise ValueError(
                    "Query is missing the context observation window."
                )

            query_window = self._resolve_window(
                query_df,
                self.window_col_,
                "query",
            )

            if query_window != self.window_hours_:
                raise ValueError(
                    "Query and context must use the same observation window. "
                    f"Context={self.window_hours_}h, "
                    f"Query={query_window}h."
                )

        # 3. Validate query identifiers when available.
        if (
            self.run_col_ in query_df.columns
            and self.sim_col_ in query_df.columns
        ):
            self._validate_unique_sim_observations(
                query_df,
                self.run_col_,
                self.sim_col_,
                "query",
            )

        # 4. Select only approved feature columns.
        # Target and metadata columns are deliberately excluded.
        query_features = query_df.loc[
            :, self.feature_columns_
        ].copy()

        # 5. Convert query features using the same semantic types.
        query_table = self._sdm.TableTensor.from_pandas(
            df=query_features,
            stypes=self.feature_stypes_,
            device=self.device,
        )

        # 6. Predict in batches to control memory usage.
        prediction_frames: list[pd.DataFrame] = []

        with self._torch.inference_mode():

            for query_batch in query_table.split(batch_size):

                prediction = self.model.predict(
                    query_batch
                )

                prediction_frames.append(
                    prediction.to_pandas()
                )

        if not prediction_frames:
            return np.empty(
                (0, 2),
                dtype=np.float32,
            )

        probabilities_df = pd.concat(
            prediction_frames,
            ignore_index=True,
        )

        # 7. Select probabilities by class name.
        # Never assume a fixed positional class order.
        column_lookup = {
            str(column): column
            for column in probabilities_df.columns
        }

        if (
            "0" not in column_lookup
            or "1" not in column_lookup
        ):
            raise ValueError(
                "Expected probability columns for classes 0 and 1. "
                f"Received: {list(probabilities_df.columns)}"
            )

        probabilities = probabilities_df.loc[
            :,
            [
                column_lookup["0"],
                column_lookup["1"],
            ],
        ].to_numpy(dtype=np.float32)

        # 8. Validate prediction output.
        expected_shape = (len(query_df), 2)

        if probabilities.shape != expected_shape:
            raise ValueError(
                f"Unexpected prediction shape: {probabilities.shape}. "
                f"Expected: {expected_shape}."
            )

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Predictions contain non-finite values."
            )

        if (
            (probabilities < -1e-6).any()
            or (probabilities > 1.0 + 1e-6).any()
        ):
            raise ValueError(
                "Predicted probabilities must be within [0, 1]."
            )

        return probabilities

    # ---------------------------------------------------------
    # Convenience methods
    # ---------------------------------------------------------

    def predict_scores(
        self,
        query_df: pd.DataFrame,
        batch_size: int = 1024,
    ) -> np.ndarray:
        """
        Return SIM-Box probability scores.

        The returned array has one score per query row.
        """

        probabilities = self.predict_proba(
            query_df,
            batch_size=batch_size,
        )

        # Class 1 represents SIM-Box.
        return probabilities[:, 1]

    def get_context_summary(self) -> dict[str, Any]:
        """Return information about the active context."""

        if not self.is_fitted_ or self.context_summary_ is None:
            raise RuntimeError(
                "No active Kumo context is available."
            )

        return dict(self.context_summary_)

    def clear(self) -> None:
        """Release the cached context after evaluation."""

        self.model.clear()

        self.is_fitted_ = False
        self.context_summary_ = None
        self.window_hours_ = None
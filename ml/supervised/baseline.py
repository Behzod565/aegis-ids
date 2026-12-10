"""Streaming multiclass baseline for CIC-IDS2017."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class BaselineConfig:
    """Reproducible baseline experiment configuration."""

    random_state: int = 42
    chunk_size: int = 10_000
    alpha: float = 0.0001
    epochs: int = 1
    class_weight: str | dict[str, float] | None = None
    output_dir: str = "models/baseline"
    shuffle_training: bool = False
    shuffle_buffer_size: int = 100_000

    def to_dict(self) -> dict:
        return asdict(self)


class StreamingPreprocessor:
    """Training-fitted numeric imputation and incremental scaling."""

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.feature_names: list[str] | None = None
        self.means: np.ndarray | None = None
        self._counts: np.ndarray | None = None
        self._sums: np.ndarray | None = None
        self._fitted = False

    @staticmethod
    def _to_numeric_array(features: pd.DataFrame) -> np.ndarray:
        if features.empty or features.shape[1] == 0:
            raise ValueError("Feature matrix is empty.")

        non_numeric = features.select_dtypes(
            exclude="number"
        ).columns.tolist()

        if non_numeric:
            raise ValueError(
                f"Non-numeric features found: {non_numeric}"
            )

        values = features.to_numpy(dtype=np.float64, copy=True)
        values[~np.isfinite(values)] = np.nan
        return values

    def partial_fit(self, features: pd.DataFrame) -> None:
        values = self._to_numeric_array(features)

        if self.feature_names is None:
            self.feature_names = features.columns.tolist()
            self._counts = np.zeros(
                values.shape[1], dtype=np.int64
            )
            self._sums = np.zeros(
                values.shape[1], dtype=np.float64
            )
        elif features.columns.tolist() != self.feature_names:
            raise ValueError("Feature columns or order changed.")

        valid = np.isfinite(values)
        self._counts += valid.sum(axis=0)
        self._sums += np.where(
            valid, values, 0.0
        ).sum(axis=0)

        self.scaler.partial_fit(values)

    def finalize(self) -> None:
        if self._counts is None or self._sums is None:
            raise RuntimeError("No training data has been fitted.")

        if np.any(self._counts == 0):
            missing = [
                self.feature_names[i]
                for i in np.flatnonzero(self._counts == 0)
            ]
            raise ValueError(
                f"Features entirely missing in training data: {missing}"
            )

        self.means = self._sums / self._counts

        if not np.isfinite(self.means).all():
            raise ValueError("Invalid training imputation statistics.")

        self._fitted = True

    def transform(self, features: pd.DataFrame) -> np.ndarray:
        if not self._fitted or self.means is None:
            raise RuntimeError(
                "Preprocessor has not been finalized."
            )

        if features.columns.tolist() != self.feature_names:
            raise ValueError("Feature columns or order changed.")

        values = self._to_numeric_array(features)
        missing = ~np.isfinite(values)

        if missing.any():
            replacement = np.broadcast_to(
                self.means, values.shape
            )
            values[missing] = replacement[missing]

        transformed = self.scaler.transform(values)

        if not np.isfinite(transformed).all():
            raise ValueError(
                "Preprocessing produced non-finite values."
            )

        return transformed

    def metadata(self) -> dict:
        if not self._fitted:
            raise RuntimeError(
                "Preprocessor has not been finalized."
            )

        return {
            "features": self.feature_names,
            "imputation": "training_mean",
            "scaling": "StandardScaler",
            "training_only": True,
        }


import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.preprocessing.prepare import DatasetPreparationError


def build_preprocessing_pipeline(
    X: pd.DataFrame,
) -> ColumnTransformer:
    if X.empty or X.shape[1] == 0:
        raise DatasetPreparationError(
            "No features available for preprocessing."
        )

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    transformers = []

    if numeric_columns:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="median",
                keep_empty_features=False,
            )),
            ("scaler", StandardScaler()),
        ])

        transformers.append((
            "numeric",
            numeric_pipeline,
            numeric_columns,
        ))

    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="most_frequent",
            )),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            )),
        ])

        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical_columns,
        ))

    if not transformers:
        raise DatasetPreparationError(
            "No usable numerical or categorical features found."
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

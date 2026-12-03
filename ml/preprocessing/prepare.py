
import numpy as np
import pandas as pd


class DatasetPreparationError(ValueError):
    """Raised when a dataset cannot be prepared for ML."""


def separate_features_and_labels(
    df: pd.DataFrame,
    label_column: str = "Label",
):
    if df.empty:
        raise DatasetPreparationError("Dataset is empty.")

    if label_column not in df.columns:
        raise DatasetPreparationError(
            f"Label column '{label_column}' was not found."
        )

    data = df.copy()

    labels = data[label_column].astype("string").str.strip()
    valid_rows = labels.notna() & labels.ne("")

    data = data.loc[valid_rows].copy()
    labels = labels.loc[valid_rows]

    if data.empty:
        raise DatasetPreparationError(
            "Dataset contains no rows with valid labels."
        )

    features = data.drop(columns=[label_column])

    # Convert columns to numeric only when all non-missing
    # values can be converted successfully.
    for column in features.columns:
        if not pd.api.types.is_numeric_dtype(features[column]):
            try:
                features[column] = pd.to_numeric(
                    features[column],
                    errors="raise",
                )
            except (ValueError, TypeError):
                features[column] = features[column].astype("string")

    # Replace infinite numeric values with missing values.
    numeric_columns = features.select_dtypes(
        include=["number"]
    ).columns

    features[numeric_columns] = features[
        numeric_columns
    ].replace([np.inf, -np.inf], np.nan)

    # Drop columns that contain no usable values.
    dropped_columns = [
        column
        for column in features.columns
        if features[column].isna().all()
    ]

    features = features.drop(columns=dropped_columns)

    if features.empty:
        raise DatasetPreparationError(
            "No usable features were found."
        )

    labels = labels.astype(str)

    return features, labels, dropped_columns


def impute_missing_values(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
):
    if list(X_train.columns) != list(X_test.columns):
        raise DatasetPreparationError(
            "Training and testing features must have identical columns."
        )

    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)

    all_missing = X_train.columns[
        X_train.isna().all()
    ].tolist()

    X_train = X_train.drop(columns=all_missing)
    X_test = X_test.drop(columns=all_missing)

    if X_train.empty or X_train.shape[1] == 0:
        raise DatasetPreparationError(
            "No usable features remain after cleaning."
        )

    medians = X_train.select_dtypes(
        include=["number"]
    ).median()

    X_train = X_train.copy()
    X_test = X_test.copy()

    X_train[medians.index] = X_train[
        medians.index
    ].fillna(medians)

    X_test[medians.index] = X_test[
        medians.index
    ].fillna(medians)

    return X_train, X_test, all_missing

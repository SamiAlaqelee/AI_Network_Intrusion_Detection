import numpy as np
import pandas as pd


def preprocess_dataframe(df, preprocessing_objects):
    """Apply the fitted preprocessing objects to network traffic data."""

    numerical_columns = preprocessing_objects["numerical_columns"]
    categorical_columns = preprocessing_objects["categorical_columns"]
    feature_columns = preprocessing_objects["feature_columns"]

    scaler = preprocessing_objects["scaler"]
    encoder = preprocessing_objects["encoder"]

    # Validate required columns
    missing_columns = [
        col for col in feature_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Select features in the original training order
    X = df[feature_columns].copy()

    if X.isnull().any().any():
        raise ValueError("Input data contains missing values.")

    # Convert numerical columns
    for col in numerical_columns:
        X[col] = pd.to_numeric(X[col], errors="raise")

    # Apply fitted transformations
    X_numeric = scaler.transform(X[numerical_columns])
    X_categorical = encoder.transform(X[categorical_columns])

    # Combine numerical and categorical features
    X_processed = np.hstack([
        X_numeric,
        X_categorical
    ]).astype(np.float32)

    expected_features = len(
        preprocessing_objects["processed_feature_names"]
    )

    if X_processed.shape[1] != expected_features:
        raise ValueError(
            f"Expected {expected_features} features, "
            f"got {X_processed.shape[1]}"
        )

    return X_processed

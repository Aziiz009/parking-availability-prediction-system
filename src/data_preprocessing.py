"""Data loading and preprocessing helpers for training and prediction.

This module keeps all feature engineering in one place so the training script,
prediction helpers, tests, and Streamlit app use the same input structure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "parking_sample.csv"
TARGET_COLUMN = "availability_rate"

CATEGORICAL_FEATURES = ["zone_id", "zone_name", "weather", "day_type"]
NUMERICAL_FEATURES = [
    "latitude",
    "longitude",
    "hour",
    "day_of_week",
    "is_weekend",
    "event_nearby",
    "total_spaces",
    "month",
    "day_of_month",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "is_office_hour",
    "is_evening_peak",
]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


def load_parking_data(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load parking observations from a CSV file.

    Args:
        csv_path: Path to the parking data CSV.

    Returns:
        DataFrame containing the raw parking observations.

    Raises:
        FileNotFoundError: If the CSV file has not been generated yet.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Parking dataset not found at {path}. "
            "Run: python data/generate_sample_data.py"
        )
    return pd.read_csv(path)


def _is_public_holiday(date_value: pd.Timestamp) -> bool:
    """Return True for the small fixed holiday set used by the prototype."""
    fixed_holidays = {(1, 1), (5, 1), (10, 3), (12, 25), (12, 26)}
    return (date_value.month, date_value.day) in fixed_holidays


def _normalise_day_type(row: pd.Series) -> str:
    """Create a readable day type from date and weekend signals.

    Prediction input from the app provides `day_type` directly, while generated
    training rows only include dates and weekend flags. This function supports
    both cases.
    """
    provided_day_type = row.get("day_type")
    if isinstance(provided_day_type, str) and provided_day_type.strip():
        return provided_day_type.strip()
    if bool(row["is_holiday"]):
        return "Holiday"
    if int(row["is_weekend"]) == 1:
        return "Weekend"
    return "Weekday"


def add_derived_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create model-ready time and category features.

    The raw CSV contains date and hour columns because those are easy for a
    user to understand. The model receives additional numerical features that
    express daily and weekly cycles.
    """
    prepared = data.copy()

    # Convert user-readable date and hour values into reliable numeric fields.
    prepared["date"] = pd.to_datetime(prepared["date"])
    prepared["hour"] = prepared["hour"].astype(int)

    # Calendar features help the model learn weekday, weekend, and holiday use.
    prepared["day_of_week"] = prepared["date"].dt.dayofweek.astype(int)
    if "is_weekend" not in prepared.columns:
        prepared["is_weekend"] = (prepared["day_of_week"] >= 5).astype(int)
    else:
        prepared["is_weekend"] = prepared["is_weekend"].astype(int)

    prepared["is_holiday"] = prepared["date"].apply(_is_public_holiday)
    prepared["day_type"] = prepared.apply(_normalise_day_type, axis=1)
    prepared.loc[prepared["day_type"].eq("Weekend"), "is_weekend"] = 1
    prepared.loc[prepared["day_type"].eq("Weekday"), "is_weekend"] = 0

    prepared["month"] = prepared["date"].dt.month.astype(int)
    prepared["day_of_month"] = prepared["date"].dt.day.astype(int)

    # Cyclical encoding prevents midnight and 23:00 from looking far apart.
    prepared["hour_sin"] = np.sin(2 * np.pi * prepared["hour"] / 24)
    prepared["hour_cos"] = np.cos(2 * np.pi * prepared["hour"] / 24)
    prepared["day_of_week_sin"] = np.sin(2 * np.pi * prepared["day_of_week"] / 7)
    prepared["day_of_week_cos"] = np.cos(2 * np.pi * prepared["day_of_week"] / 7)

    prepared["event_nearby"] = prepared["event_nearby"].astype(int)
    # Simple demand indicators make the model behavior easier to explain.
    prepared["is_office_hour"] = (
        (prepared["hour"].between(8, 17)) & (prepared["is_weekend"].eq(0))
    ).astype(int)
    prepared["is_evening_peak"] = prepared["hour"].between(17, 20).astype(int)

    return prepared


def create_feature_target_split(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return model features and target variable from a raw dataset.

    Args:
        data: Raw parking observations containing `availability_rate`.

    Returns:
        A tuple of model input features and the target series.

    Raises:
        ValueError: If required feature or target columns are missing.
    """
    prepared = add_derived_features(data)
    missing_columns = [column for column in MODEL_FEATURES if column not in prepared]
    if missing_columns:
        raise ValueError(f"Missing required feature columns: {missing_columns}")
    if TARGET_COLUMN not in prepared:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")

    # The model predicts availability_rate, a probability-like value from 0 to 1.
    x_values = prepared[MODEL_FEATURES]
    y_values = prepared[TARGET_COLUMN].astype(float)
    return x_values, y_values


def _build_one_hot_encoder() -> OneHotEncoder:
    """Create a OneHotEncoder that works across common scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor() -> ColumnTransformer:
    """Build the preprocessing transformer used by every model.

    Categorical values are one-hot encoded and numerical values are scaled.
    The returned transformer is embedded inside each scikit-learn Pipeline so
    prediction uses exactly the same preprocessing as training.
    """
    return ColumnTransformer(
        transformers=[
            # OneHotEncoder converts zone/weather/day labels into numeric columns.
            ("categorical", _build_one_hot_encoder(), CATEGORICAL_FEATURES),
            # StandardScaler keeps numerical features on comparable scales.
            ("numerical", StandardScaler(), NUMERICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_model_pipeline(regressor: object) -> Pipeline:
    """Combine preprocessing and a regression model into one reusable pipeline.

    Args:
        regressor: Any scikit-learn compatible regression estimator.

    Returns:
        A Pipeline that can be fitted, saved with joblib, and reused later.
    """
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", regressor),
        ]
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return readable feature names from a fitted ColumnTransformer.

    The names are used to export Random Forest feature importance values for
    report discussion and model interpretation.
    """
    try:
        names: Iterable[str] = preprocessor.get_feature_names_out()
    except AttributeError:
        return MODEL_FEATURES

    clean_names = []
    for name in names:
        clean_names.append(name.replace("categorical__", "").replace("numerical__", ""))
    return clean_names

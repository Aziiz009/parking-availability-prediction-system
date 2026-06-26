"""Prediction helpers for the trained parking availability model.

The functions in this module are used by both the Streamlit interface and the
pytest test. Keeping prediction logic here avoids duplicating model loading,
feature preparation, and probability clamping in multiple files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data_preprocessing import (
    DEFAULT_DATA_PATH,
    MODEL_FEATURES,
    add_derived_features,
    load_parking_data,
)
from src.utils import clamp_probability, interpret_availability


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"


def load_trained_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> object:
    """Load the saved scikit-learn model pipeline from disk.

    Args:
        model_path: Location of the joblib file produced by training.

    Returns:
        A fitted scikit-learn Pipeline.

    Raises:
        FileNotFoundError: If training has not produced the model file yet.
    """
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {path}. Run: python -m src.train_models"
        )
    return joblib.load(path)


def _to_dataframe(input_data: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
    """Convert a single input dictionary or existing DataFrame to a DataFrame."""
    if isinstance(input_data, pd.DataFrame):
        return input_data.copy()
    return pd.DataFrame([input_data])


def _prepare_prediction_frame(input_data: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
    """Create the exact feature columns expected by the saved model.

    Args:
        input_data: One prediction dictionary or a DataFrame of prediction rows.

    Returns:
        DataFrame containing the same feature columns used during training.

    Raises:
        ValueError: If user input is missing a required prediction field.
    """
    # Reuse training feature engineering so app predictions match model training.
    prepared = add_derived_features(_to_dataframe(input_data))
    missing_columns = [column for column in MODEL_FEATURES if column not in prepared]
    if missing_columns:
        raise ValueError(f"Missing required prediction columns: {missing_columns}")
    return prepared[MODEL_FEATURES]


def predict_availability(
    input_data: dict[str, Any] | pd.DataFrame,
    model: object | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> float | list[float]:
    """Predict parking availability probability for one or more rows.

    Args:
        input_data: A dictionary for one prediction or a DataFrame for multiple
            predictions. Required fields include zone, location, date, hour,
            weather, event flag, and total spaces.
        model: Optional already-loaded model pipeline.
        model_path: Path used when model is not supplied.

    Returns:
        A single float for one input row, or a list of floats for multiple rows.
    """
    trained_model = model if model is not None else load_trained_model(model_path)
    features = _prepare_prediction_frame(input_data)
    raw_predictions = trained_model.predict(features)

    # Regression can slightly overshoot; clamping keeps results interpretable.
    probabilities = [clamp_probability(value) for value in np.ravel(raw_predictions)]
    if len(probabilities) == 1:
        return probabilities[0]
    return probabilities


def load_zone_catalog(data_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load one row per parking zone from the sample dataset.

    Args:
        data_path: CSV file containing parking observations.

    Returns:
        DataFrame with zone metadata needed for ranked predictions.
    """
    data = load_parking_data(data_path)
    zone_columns = ["zone_id", "zone_name", "latitude", "longitude", "total_spaces"]
    return (
        data[zone_columns]
        .drop_duplicates(subset=["zone_id"])
        .sort_values("zone_name")
        .reset_index(drop=True)
    )


def rank_zones(
    user_input: dict[str, Any],
    zones: pd.DataFrame | list[dict[str, Any]],
    model: object | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> pd.DataFrame:
    """Rank candidate zones by predicted parking availability.

    Args:
        user_input: Shared date, hour, weather, day type, and event fields.
        zones: Zone metadata containing zone_id, zone_name, latitude, longitude,
            and total_spaces.
        model: Optional already-loaded model pipeline.
        model_path: Path used when model is not supplied.

    Returns:
        DataFrame sorted from highest to lowest predicted availability.
    """
    zone_frame = zones.copy() if isinstance(zones, pd.DataFrame) else pd.DataFrame(zones)
    prediction_rows = []

    for _, zone in zone_frame.iterrows():
        # Combine shared user inputs with each candidate zone's metadata.
        row = {**user_input, **zone.to_dict()}
        prediction_rows.append(row)

    trained_model = model if model is not None else load_trained_model(model_path)
    probabilities = predict_availability(pd.DataFrame(prediction_rows), model=trained_model)

    # Present both numeric probabilities and plain-language interpretations.
    ranked = zone_frame.copy()
    ranked["availability_probability"] = probabilities
    ranked["availability_percent"] = ranked["availability_probability"].map(
        lambda value: round(value * 100, 1)
    )
    ranked["interpretation"] = ranked["availability_probability"].map(
        interpret_availability
    )
    return ranked.sort_values(
        "availability_probability",
        ascending=False,
    ).reset_index(drop=True)

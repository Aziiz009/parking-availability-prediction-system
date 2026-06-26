"""Tests for parking availability prediction."""

from __future__ import annotations

import pytest

from src.predict import DEFAULT_MODEL_PATH, predict_availability


def test_predict_availability_returns_probability_between_zero_and_one() -> None:
    """Prediction output should always be a valid probability."""
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Saved model not found. Run: python -m src.train_models")

    sample_input = {
        "zone_id": "Z001",
        "zone_name": "Central Station",
        "latitude": 52.5208,
        "longitude": 13.4095,
        "date": "2025-03-18",
        "hour": 9,
        "weather": "Clear",
        "day_type": "Weekday",
        "event_nearby": 0,
        "total_spaces": 145,
    }

    prediction = predict_availability(sample_input)

    assert isinstance(prediction, float)
    assert 0.0 <= prediction <= 1.0

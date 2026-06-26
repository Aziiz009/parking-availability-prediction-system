"""Utility functions shared by the app, prediction module, and tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def clamp_probability(value: float) -> float:
    """Clamp a numeric prediction to the valid probability range [0, 1].

    Regression models can produce small values outside the target range. The
    app displays probabilities, so outputs must remain valid and readable.
    """
    return max(0.0, min(1.0, float(value)))


def interpret_availability(probability: float) -> str:
    """Convert a probability into a non-specialist availability label.

    Args:
        probability: Predicted availability between 0 and 1.

    Returns:
        Low, medium, or high availability text for the user interface.
    """
    if probability >= 0.70:
        return "High availability"
    if probability >= 0.40:
        return "Medium availability"
    return "Low availability"


def format_probability(probability: float) -> str:
    """Format a probability value as a percentage string for display."""
    return f"{probability * 100:.1f}%"


def load_model_comparison(path: Path) -> pd.DataFrame | None:
    """Load saved model metrics if the training output exists.

    Args:
        path: CSV path written by the training script.

    Returns:
        DataFrame of model metrics, or None if the file is unavailable.
    """
    if not path.exists():
        return None
    return pd.read_csv(path)

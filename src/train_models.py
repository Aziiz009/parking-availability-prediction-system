"""Train and compare regression models for parking availability prediction.

The script is intentionally straightforward for a university portfolio: load
data, build consistent preprocessing pipelines, compare three regressors, save
metrics, and persist the best model for the Streamlit app.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from src.data_preprocessing import (
    DEFAULT_DATA_PATH,
    build_model_pipeline,
    create_feature_target_split,
    get_feature_names,
    load_parking_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_COMPARISON_PATH = OUTPUTS_DIR / "model_comparison.csv"
FEATURE_IMPORTANCE_PATH = OUTPUTS_DIR / "feature_importance.csv"
RANDOM_SEED = 42


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate regression metrics for predicted availability rates.

    Args:
        y_true: Actual availability rates from the test split.
        y_pred: Model predictions before probability clamping.

    Returns:
        Dictionary containing MAE, RMSE, and R2 values.
    """
    # Evaluation is performed on valid probability values because availability
    # rates cannot be lower than 0 or higher than 1.
    clipped_predictions = np.clip(y_pred, 0.0, 1.0)
    return {
        "MAE": mean_absolute_error(y_true, clipped_predictions),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, clipped_predictions))),
        "R2": r2_score(y_true, clipped_predictions),
    }


def build_candidate_models() -> dict[str, object]:
    """Create the regression models required by the project brief.

    Returns:
        Mapping of display names to unfitted scikit-learn regressors.
    """
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=10,
            min_samples_leaf=15,
            random_state=RANDOM_SEED,
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=5,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }


def save_feature_importance(random_forest_pipeline: object) -> None:
    """Save feature importance values from the fitted Random Forest model.

    Args:
        random_forest_pipeline: Fitted pipeline whose final step is a Random
            Forest regressor.
    """
    preprocessor = random_forest_pipeline.named_steps["preprocessor"]
    model = random_forest_pipeline.named_steps["model"]

    if not hasattr(model, "feature_importances_"):
        print("Random Forest feature importances are not available.")
        return

    feature_names = get_feature_names(preprocessor)
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    FEATURE_IMPORTANCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
    print(f"Saved feature importance to {FEATURE_IMPORTANCE_PATH}")


def train_and_compare_models(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Train candidate models, save outputs, and return the comparison table.

    Args:
        data_path: CSV file containing generated or historical parking data.

    Returns:
        DataFrame sorted by RMSE, with the best model in the first row.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    data = load_parking_data(data_path)
    x_values, y_values = create_feature_target_split(data)

    # The holdout test split estimates performance on unseen observations.
    x_train, x_test, y_train, y_test = train_test_split(
        x_values,
        y_values,
        test_size=0.20,
        random_state=RANDOM_SEED,
    )

    trained_models: dict[str, object] = {}
    comparison_rows: list[dict[str, float | str]] = []

    for model_name, regressor in build_candidate_models().items():
        # Every candidate receives the same preprocessing for a fair comparison.
        pipeline = build_model_pipeline(regressor)
        pipeline.fit(x_train, y_train)

        # Compare models using standard regression metrics.
        predictions = pipeline.predict(x_test)
        metrics = evaluate_predictions(y_test, predictions)

        trained_models[model_name] = pipeline
        comparison_rows.append({"model": model_name, **metrics})

        print(f"\n{model_name}")
        print(f"  MAE : {metrics['MAE']:.4f}")
        print(f"  RMSE: {metrics['RMSE']:.4f}")
        print(f"  R2  : {metrics['R2']:.4f}")

    comparison = pd.DataFrame(comparison_rows).sort_values("RMSE", ascending=True)
    comparison.to_csv(MODEL_COMPARISON_PATH, index=False)

    # The model with the lowest RMSE is saved for prediction in the app.
    best_model_name = str(comparison.iloc[0]["model"])
    best_pipeline = trained_models[best_model_name]
    joblib.dump(best_pipeline, BEST_MODEL_PATH)

    print("\nModel comparison saved to:", MODEL_COMPARISON_PATH)
    print(f"Best model: {best_model_name}")
    print("Saved best model to:", BEST_MODEL_PATH)

    random_forest_pipeline = trained_models["Random Forest Regressor"]
    save_feature_importance(random_forest_pipeline)

    return comparison


def main() -> None:
    """Run the complete training workflow from the command line."""
    train_and_compare_models()


if __name__ == "__main__":
    main()

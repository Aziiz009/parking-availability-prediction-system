"""Streamlit app for the Autonomous Parking Space Availability Prediction System.

The app loads the trained model, accepts user-selected parking conditions, and
displays both a selected-zone prediction and a ranked list of candidate zones.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from src.data_preprocessing import DEFAULT_DATA_PATH
from src.predict import (
    DEFAULT_MODEL_PATH,
    load_trained_model,
    load_zone_catalog,
    predict_availability,
    rank_zones,
)
from src.train_models import MODEL_COMPARISON_PATH
from src.utils import format_probability, interpret_availability, load_model_comparison


st.set_page_config(
    page_title="Autonomous Parking Space Availability Prediction System",
    page_icon="P",
    layout="wide",
)


@st.cache_data
def cached_zones() -> pd.DataFrame:
    """Load parking zones once for the Streamlit session.

    Returns:
        DataFrame containing one row per parking zone.
    """
    return load_zone_catalog()


@st.cache_resource
def cached_model() -> object:
    """Load the trained model once for the Streamlit session.

    Returns:
        Fitted scikit-learn Pipeline saved by `src.train_models`.
    """
    return load_trained_model()


def build_user_input(
    selected_date: dt.date,
    hour: int,
    weather: str,
    day_type: str,
    event_nearby: bool,
) -> dict[str, object]:
    """Build the shared prediction input from sidebar controls.

    The selected zone metadata is added later so the same user inputs can be
    reused for every zone in the ranked table.
    """
    return {
        "date": selected_date.isoformat(),
        "hour": int(hour),
        "weather": weather,
        "day_type": day_type,
        "event_nearby": int(event_nearby),
    }


def plot_ranked_zones(ranked_zones: pd.DataFrame) -> None:
    """Display a compact bar chart of ranked parking zones.

    Streamlit's native chart keeps the app usable even if the user launches it
    from a Python environment that has Streamlit but not matplotlib installed.
    """
    chart_data = (
        ranked_zones.sort_values("availability_probability", ascending=False)
        .set_index("zone_name")[["availability_percent"]]
        .rename(columns={"availability_percent": "Predicted availability (%)"})
    )
    st.bar_chart(chart_data)


def show_dataframe(data: pd.DataFrame) -> None:
    """Display a dataframe across both older and newer Streamlit versions.

    Newer Streamlit versions prefer `width="stretch"`, while older versions
    still require `use_container_width=True`.
    """
    try:
        st.dataframe(data, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(data, use_container_width=True, hide_index=True)


def main() -> None:
    """Run the Streamlit user interface."""
    st.title("Autonomous Parking Space Availability Prediction System")
    st.caption("Research prototype for ranking parking zones by predicted availability.")

    if not DEFAULT_MODEL_PATH.exists():
        st.error(
            "The trained model is missing. Run `python data/generate_sample_data.py` "
            "and then `python -m src.train_models` before starting the app."
        )
        st.stop()
    if not DEFAULT_DATA_PATH.exists():
        st.error(
            "The sample dataset is missing. Run `python data/generate_sample_data.py` "
            "and then `python -m src.train_models` before starting the app."
        )
        st.stop()

    # Load lightweight zone metadata and the persisted training pipeline.
    zones = cached_zones()
    model = cached_model()

    # Sidebar controls define the scenario for prediction.
    st.sidebar.header("Prediction inputs")
    selected_zone_name = st.sidebar.selectbox(
        "Parking zone",
        zones["zone_name"].tolist(),
    )
    selected_date = st.sidebar.date_input("Date", value=dt.date.today())
    hour = st.sidebar.slider("Hour", min_value=0, max_value=23, value=9)
    weather = st.sidebar.selectbox(
        "Weather",
        ["Clear", "Cloudy", "Rain", "Snow", "Fog"],
    )
    day_type = st.sidebar.selectbox("Day type", ["Weekday", "Weekend", "Holiday"])
    event_nearby = st.sidebar.checkbox("Event nearby")

    shared_input = build_user_input(
        selected_date=selected_date,
        hour=hour,
        weather=weather,
        day_type=day_type,
        event_nearby=event_nearby,
    )
    selected_zone = zones.loc[zones["zone_name"].eq(selected_zone_name)].iloc[0].to_dict()
    prediction_input = {**shared_input, **selected_zone}
    # Predict a probability for the selected zone.
    probability = float(predict_availability(prediction_input, model=model))

    left_column, right_column = st.columns([1, 1.45])

    with left_column:
        st.subheader("Selected zone prediction")
        st.metric("Availability probability", format_probability(probability))
        st.progress(probability)
        st.write(f"Interpretation: **{interpret_availability(probability)}**")

        st.subheader("Methodology")
        st.write(
            "The prototype trains regression models on synthetic historical parking "
            "observations. The saved pipeline preprocesses location, time, weather, "
            "day type, and event features before predicting an availability rate."
        )

    # Use the same scenario to rank all available parking zones.
    ranked = rank_zones(shared_input, zones, model=model)
    display_ranked = ranked[
        [
            "zone_name",
            "total_spaces",
            "availability_percent",
            "interpretation",
        ]
    ].rename(
        columns={
            "zone_name": "Zone",
            "total_spaces": "Total spaces",
            "availability_percent": "Availability (%)",
            "interpretation": "Chance",
        }
    )

    with right_column:
        st.subheader("Ranked nearby zones")
        show_dataframe(display_ranked)
        plot_ranked_zones(ranked)

    model_comparison = load_model_comparison(MODEL_COMPARISON_PATH)
    if model_comparison is not None:
        st.subheader("Model comparison")
        show_dataframe(model_comparison)


if __name__ == "__main__":
    main()

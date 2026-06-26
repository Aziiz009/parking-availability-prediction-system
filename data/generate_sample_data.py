"""Generate a realistic synthetic dataset for the parking availability project.

The generated data is not intended to represent a real city. It is designed to
capture plausible parking patterns so the machine-learning pipeline can be
demonstrated without depending on external data sources.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "parking_sample.csv"
RANDOM_SEED = 42


def build_zone_catalog() -> list[dict[str, float | int | str]]:
    """Return parking zones with location, capacity, and centrality metadata.

    The centrality score is a synthetic demand indicator. Higher values
    represent busier central zones where parking is usually harder to find.
    """
    return [
        {
            "zone_id": "Z001",
            "zone_name": "Central Station",
            "latitude": 52.5208,
            "longitude": 13.4095,
            "total_spaces": 145,
            "centrality": 0.95,
        },
        {
            "zone_id": "Z002",
            "zone_name": "University Campus",
            "latitude": 52.5126,
            "longitude": 13.3260,
            "total_spaces": 180,
            "centrality": 0.78,
        },
        {
            "zone_id": "Z003",
            "zone_name": "Shopping District",
            "latitude": 52.5049,
            "longitude": 13.3351,
            "total_spaces": 220,
            "centrality": 0.86,
        },
        {
            "zone_id": "Z004",
            "zone_name": "Business Quarter",
            "latitude": 52.5101,
            "longitude": 13.3894,
            "total_spaces": 160,
            "centrality": 0.90,
        },
        {
            "zone_id": "Z005",
            "zone_name": "Residential North",
            "latitude": 52.5482,
            "longitude": 13.3846,
            "total_spaces": 260,
            "centrality": 0.45,
        },
        {
            "zone_id": "Z006",
            "zone_name": "City Park",
            "latitude": 52.5163,
            "longitude": 13.4690,
            "total_spaces": 130,
            "centrality": 0.58,
        },
        {
            "zone_id": "Z007",
            "zone_name": "Airport Shuttle",
            "latitude": 52.4910,
            "longitude": 13.2831,
            "total_spaces": 300,
            "centrality": 0.35,
        },
        {
            "zone_id": "Z008",
            "zone_name": "Sports Arena",
            "latitude": 52.5146,
            "longitude": 13.2395,
            "total_spaces": 210,
            "centrality": 0.62,
        },
    ]


def choose_weather(rng: np.random.Generator) -> str:
    """Sample a weather condition using simple prototype weights.

    Args:
        rng: NumPy random generator used for reproducible sampling.

    Returns:
        One weather label from the supported app options.
    """
    weather_options = ["Clear", "Cloudy", "Rain", "Snow", "Fog"]
    probabilities = [0.48, 0.28, 0.16, 0.04, 0.04]
    return str(rng.choice(weather_options, p=probabilities))


def is_public_holiday(date_value: pd.Timestamp) -> bool:
    """Mark a small set of fixed-date holidays for the synthetic example.

    Args:
        date_value: Date to classify.

    Returns:
        True if the date is treated as a public holiday in the prototype.
    """
    fixed_holidays = {(1, 1), (5, 1), (10, 3), (12, 25), (12, 26)}
    return (date_value.month, date_value.day) in fixed_holidays


def estimate_occupancy_rate(
    *,
    hour: int,
    is_weekend: bool,
    is_holiday: bool,
    weather: str,
    event_nearby: bool,
    centrality: float,
    rng: np.random.Generator,
) -> float:
    """Estimate a plausible occupancy rate before converting it to spaces.

    The formula deliberately encodes the project requirements:
    - central areas are busier,
    - office hours have lower availability,
    - events make parking harder,
    - weekends follow a different pattern,
    - bad weather slightly shifts demand.
    """
    occupancy = 0.34 + (0.28 * centrality)

    if is_weekend or is_holiday:
        if 10 <= hour <= 18:
            occupancy += 0.08
        if 18 <= hour <= 23:
            occupancy += 0.14
        if 0 <= hour <= 7:
            occupancy -= 0.10
    else:
        if 8 <= hour <= 17:
            occupancy += 0.20
        if 17 <= hour <= 19:
            occupancy += 0.10
        if 0 <= hour <= 6:
            occupancy -= 0.14

    if event_nearby:
        occupancy += 0.22

    weather_effects = {
        "Clear": -0.02,
        "Cloudy": 0.00,
        "Rain": 0.04,
        "Snow": 0.07,
        "Fog": 0.03,
    }
    occupancy += weather_effects.get(weather, 0.0)

    occupancy += float(rng.normal(loc=0.0, scale=0.06))
    return float(np.clip(occupancy, 0.05, 0.98))


def generate_sample_data(
    output_path: Path = OUTPUT_PATH,
    days: int = 180,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate and save synthetic parking observations.

    Args:
        output_path: CSV path where the dataset will be written.
        days: Number of days to simulate. With 8 zones and 24 hours, the
            default creates 34,560 rows.
        seed: Random seed for reproducible output.

    Returns:
        The generated dataset as a pandas DataFrame.
    """
    rng = np.random.default_rng(seed)
    zones = build_zone_catalog()
    start_date = pd.Timestamp("2025-01-01")
    rows: list[dict[str, float | int | str]] = []

    for day_offset in range(days):
        current_date = start_date + pd.Timedelta(days=day_offset)
        day_of_week = int(current_date.dayofweek)
        is_weekend = day_of_week >= 5
        is_holiday = is_public_holiday(current_date)

        for hour in range(24):
            weather = choose_weather(rng)

            for zone in zones:
                centrality = float(zone["centrality"])

                # Event probability is higher for central areas and the arena.
                event_probability = 0.03 + (0.05 * centrality)
                if zone["zone_id"] == "Z008" and 17 <= hour <= 22:
                    event_probability += 0.18
                if is_weekend and 12 <= hour <= 22:
                    event_probability += 0.05

                event_nearby = bool(rng.random() < event_probability)
                occupancy_rate = estimate_occupancy_rate(
                    hour=hour,
                    is_weekend=is_weekend,
                    is_holiday=is_holiday,
                    weather=weather,
                    event_nearby=event_nearby,
                    centrality=centrality,
                    rng=rng,
                )

                total_spaces = int(zone["total_spaces"])
                occupied_spaces = int(round(total_spaces * occupancy_rate))
                available_spaces = total_spaces - occupied_spaces

                # The machine-learning target is available spaces as a rate.
                availability_rate = available_spaces / total_spaces

                rows.append(
                    {
                        "zone_id": str(zone["zone_id"]),
                        "zone_name": str(zone["zone_name"]),
                        "latitude": float(zone["latitude"]),
                        "longitude": float(zone["longitude"]),
                        "date": current_date.date().isoformat(),
                        "hour": hour,
                        "day_of_week": day_of_week,
                        "is_weekend": int(is_weekend),
                        "weather": weather,
                        "event_nearby": int(event_nearby),
                        "total_spaces": total_spaces,
                        "occupied_spaces": occupied_spaces,
                        "available_spaces": available_spaces,
                        "availability_rate": round(availability_rate, 4),
                    }
                )

    data = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    return data


def main() -> None:
    """Generate the sample CSV file from the command line."""
    data = generate_sample_data()
    print(f"Generated {len(data):,} rows.")
    print(f"Saved synthetic parking data to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

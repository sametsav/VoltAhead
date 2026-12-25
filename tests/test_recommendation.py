"""Tests for VoltAhead's location-aware station recommendation ranking."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recommendation import haversine_distance_km, rank_stations  # noqa: E402


PREDICTION_TIME = "2023-01-15T16:30:00"
HORIZON = 30
TARGET_TIME = "2023-01-15T17:00:00"

# Real coordinates from outputs/tables/selected_stations.csv.
STATIONS = [
    {"station_id": 1847, "latitude": 22.538613, "longitude": 114.051136},
    {"station_id": 1835, "latitude": 22.541915, "longitude": 114.048537},
    {"station_id": 1848, "latitude": 22.537910, "longitude": 114.051237},
]


def make_prediction(
    station_id,
    probability=0.8,
    predicted=1,
    time=PREDICTION_TIME,
    horizon=HORIZON,
    target_time=TARGET_TIME,
):
    """Build one record using the real shared evaluation output column names."""
    return {
        "station_id": station_id,
        "time": time,
        "target_time": target_time,
        "prediction_horizon": horizon,
        "y_true": 1,
        "y_pred": predicted,
        "y_prob": probability,
        "model_name": "random_forest",
        "model_version": "initial",
        "threshold": 0.5,
    }


def make_predictions(*records):
    return pd.DataFrame(records)


def make_request(**overrides):
    request = {
        "user_latitude": 22.538613,
        "user_longitude": 114.051136,
        "radius_km": 5.0,
        "prediction_timestamp": PREDICTION_TIME,
        "prediction_horizon": HORIZON,
    }
    request.update(overrides)
    return request


@pytest.fixture(scope="module")
def real_station_metadata():
    return pd.read_csv(ROOT / "outputs" / "tables" / "selected_stations.csv")


def test_ranks_by_probability_before_distance():
    predictions = make_predictions(
        make_prediction(1847, probability=0.70),
        make_prediction(1835, probability=0.95),
        make_prediction(1848, probability=0.85),
    )

    result = rank_stations(predictions, STATIONS, make_request())

    assert [item["station_id"] for item in result] == ["1835", "1848", "1847"]
    assert [item["rank"] for item in result] == [1, 2, 3]


def test_equal_probability_uses_shorter_distance_as_tiebreaker():
    predictions = make_predictions(
        make_prediction(1847, probability=0.90),
        make_prediction(1835, probability=0.90),
    )

    result = rank_stations(predictions, STATIONS[:2], make_request())

    assert result[0]["station_id"] == "1847"
    assert result[0]["distance_km"] < result[1]["distance_km"]


def test_equal_probability_and_distance_uses_numeric_station_id_order():
    same_location = [
        {"station_id": 10, "latitude": 22.538613, "longitude": 114.051136},
        {"station_id": 2, "latitude": 22.538613, "longitude": 114.051136},
    ]
    predictions = make_predictions(
        make_prediction(10, probability=0.9),
        make_prediction(2, probability=0.9),
    )

    result = rank_stations(predictions, same_location, make_request())

    assert [item["station_id"] for item in result] == ["2", "10"]


def test_station_outside_radius_is_excluded():
    result = rank_stations(
        make_predictions(make_prediction(1835, probability=0.9)),
        [STATIONS[1]],
        make_request(radius_km=0.1),
    )
    assert result == []


def test_station_exactly_at_radius_is_included():
    station = STATIONS[1]
    exact_distance = haversine_distance_km(
        22.538613, 114.051136, station["latitude"], station["longitude"]
    )

    result = rank_stations(
        make_predictions(make_prediction(1835)),
        [station],
        make_request(radius_km=exact_distance),
    )

    assert len(result) == 1
    assert result[0]["station_id"] == "1835"


def test_missing_or_invalid_station_coordinates_are_skipped():
    metadata = [
        {"station_id": 1847, "latitude": None, "longitude": 114.051136},
        {"station_id": 1835, "latitude": 999, "longitude": 114.048537},
    ]
    predictions = make_predictions(
        make_prediction(1847),
        make_prediction(1835),
    )

    assert rank_stations(predictions, metadata, make_request()) == []


def test_station_without_matching_prediction_is_skipped():
    result = rank_stations(
        make_predictions(make_prediction(1847)),
        STATIONS,
        make_request(),
    )
    assert [item["station_id"] for item in result] == ["1847"]


def test_other_timestamps_and_horizons_are_ignored():
    predictions = make_predictions(
        make_prediction(1847, probability=0.99, time="2023-01-15T16:35:00"),
        make_prediction(1835, probability=0.98, horizon=60),
        make_prediction(1848, probability=0.75),
    )

    result = rank_stations(predictions, STATIONS, make_request())

    assert [item["station_id"] for item in result] == ["1848"]


@pytest.mark.parametrize("horizon", [30, 40, 60])
def test_all_supported_prediction_horizons_are_accepted(horizon):
    target = (pd.Timestamp(PREDICTION_TIME) + pd.Timedelta(minutes=horizon)).isoformat()
    predictions = make_predictions(
        make_prediction(1847, horizon=horizon, target_time=target)
    )

    result = rank_stations(
        predictions,
        [STATIONS[0]],
        make_request(prediction_horizon=horizon),
    )

    assert len(result) == 1
    assert result[0]["prediction_horizon"] == horizon


def test_target_time_must_match_prediction_time_plus_horizon():
    predictions = make_predictions(
        make_prediction(1847, target_time="2023-01-15T17:05:00")
    )
    with pytest.raises(ValueError, match="target_time"):
        rank_stations(predictions, STATIONS, make_request())


@pytest.mark.parametrize("invalid_probability", [-0.01, 1.01, float("nan")])
def test_probability_must_be_finite_and_between_zero_and_one(invalid_probability):
    predictions = make_predictions(
        make_prediction(1847, probability=invalid_probability)
    )
    with pytest.raises(ValueError, match="y_prob"):
        rank_stations(predictions, STATIONS, make_request())


@pytest.mark.parametrize("invalid_prediction", [2, -1, 0.5, float("nan"), True])
def test_y_pred_must_be_binary(invalid_prediction):
    predictions = make_predictions(
        make_prediction(1847, predicted=invalid_prediction)
    )
    with pytest.raises(ValueError, match="y_pred"):
        rank_stations(predictions, STATIONS, make_request())


def test_duplicate_matching_predictions_raise_error():
    predictions = make_predictions(
        make_prediction(1847),
        make_prediction(1847),
    )
    with pytest.raises(ValueError, match="Duplicate matching prediction"):
        rank_stations(predictions, STATIONS, make_request())


def test_duplicate_station_metadata_ids_raise_error():
    duplicate_metadata = [STATIONS[0], dict(STATIONS[0])]
    predictions = make_predictions(make_prediction(1847))

    with pytest.raises(ValueError, match="Duplicate station metadata"):
        rank_stations(predictions, duplicate_metadata, make_request())


def test_integer_and_string_station_ids_match():
    predictions = make_predictions(make_prediction("1847"))
    result = rank_stations(predictions, [STATIONS[0]], make_request())
    assert result[0]["station_id"] == "1847"


def test_station_metadata_dataframe_is_supported():
    metadata = pd.DataFrame(STATIONS)
    predictions = make_predictions(make_prediction(1847))

    result = rank_stations(predictions, metadata, make_request())
    assert result[0]["station_id"] == "1847"


def test_output_matches_recommendation_contract():
    predictions = make_predictions(make_prediction(1847))
    result = rank_stations(predictions, [STATIONS[0]], make_request())

    assert set(result[0]) == {
        "rank",
        "station_id",
        "latitude",
        "longitude",
        "distance_km",
        "prediction_horizon",
        "availability_probability",
        "predicted_availability",
    }
    assert result[0]["prediction_horizon"] == 30
    assert result[0]["distance_km"] == pytest.approx(0.0)
    assert result[0]["availability_probability"] == pytest.approx(0.8)


def test_empty_predictions_return_empty_recommendations():
    empty = pd.DataFrame(columns=[
        "station_id", "time", "target_time", "prediction_horizon", "y_pred", "y_prob"
    ])
    assert rank_stations(empty, STATIONS, make_request()) == []


def test_invalid_request_values_raise_clear_errors():
    invalid_requests = [
        ({"user_latitude": 91}, "user_latitude"),
        ({"user_longitude": 181}, "user_longitude"),
        ({"radius_km": 0}, "radius_km"),
        ({"radius_km": -1}, "radius_km"),
        ({"prediction_horizon": 20}, "prediction_horizon"),
        ({"prediction_timestamp": "not-a-date"}, "prediction_timestamp"),
        ({"prediction_timestamp": "2023-01-15T16:30:00+08:00"}, "timezone-naive"),
    ]

    for changes, message in invalid_requests:
        with pytest.raises(ValueError, match=message):
            rank_stations(pd.DataFrame(columns=PREDICTION_COLUMNS_FOR_TEST), STATIONS, make_request(**changes))


def test_missing_request_field_raises_clear_error():
    request = make_request()
    del request["radius_km"]
    with pytest.raises(ValueError, match="radius_km"):
        rank_stations(pd.DataFrame(columns=PREDICTION_COLUMNS_FOR_TEST), STATIONS, request)


def test_missing_prediction_columns_raise_clear_error():
    predictions = pd.DataFrame({"station_id": [1847]})
    with pytest.raises(ValueError, match="required columns"):
        rank_stations(predictions, STATIONS, make_request())


def test_timezone_aware_prediction_timestamps_are_rejected():
    predictions = make_predictions(
        make_prediction(1847, time="2023-01-15T16:30:00+08:00")
    )
    with pytest.raises(ValueError, match="timezone-naive"):
        rank_stations(predictions, STATIONS, make_request())


def test_haversine_distance_is_symmetric_and_zero_at_same_point():
    distance = haversine_distance_km(
        22.538613, 114.051136, 22.541915, 114.048537
    )
    reverse_distance = haversine_distance_km(
        22.541915, 114.048537, 22.538613, 114.051136
    )

    assert distance > 0
    assert distance == pytest.approx(reverse_distance)
    assert haversine_distance_km(
        22.538613, 114.051136, 22.538613, 114.051136
    ) == pytest.approx(0.0)


def test_real_selected_station_file_has_valid_coordinates(real_station_metadata):
    metadata = real_station_metadata

    assert len(metadata) == 100
    assert metadata["station_id"].is_unique
    assert metadata[["latitude", "longitude"]].notna().all().all()
    assert metadata["latitude"].between(-90, 90).all()
    assert metadata["longitude"].between(-180, 180).all()
    assert metadata.duplicated(["latitude", "longitude"]).sum() == 8


def test_real_stations_with_shared_coordinates_are_not_deduplicated(real_station_metadata):
    shared = real_station_metadata[
        real_station_metadata["station_id"].isin([1790, 1791])
    ]
    assert len(shared) == 2
    assert shared[["latitude", "longitude"]].nunique().max() == 1

    latitude = float(shared.iloc[0]["latitude"])
    longitude = float(shared.iloc[0]["longitude"])
    predictions = make_predictions(
        make_prediction(1790, probability=0.90),
        make_prediction(1791, probability=0.90),
    )
    request = make_request(user_latitude=latitude, user_longitude=longitude)

    result = rank_stations(predictions, shared, request)

    assert [item["station_id"] for item in result] == ["1790", "1791"]
    assert result[0]["distance_km"] == pytest.approx(result[1]["distance_km"])


PREDICTION_COLUMNS_FOR_TEST = [
    "station_id", "time", "target_time", "prediction_horizon", "y_pred", "y_prob"
]

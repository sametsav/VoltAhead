# VoltAhead Recommendation Module

`src/recommendation.py` implements the approved location-aware station filtering
and ranking logic. It does not train or load a model and does not access live
charging-station data.

## Ranking policy

1. Match the requested historical `time` and `prediction_horizon`.
2. Match predictions to station metadata by `station_id`.
3. Exclude stations with missing/invalid coordinates or no matching prediction.
4. Keep stations within the requested radius, calculated with Haversine distance.
5. Rank by descending `P(Available=1)` (`y_prob`), then ascending distance, then
   `station_id` as a deterministic tie-breaker.

Availability probability is the primary criterion. Distance is not blended into
a weighted score. Stations with different IDs are retained even when they share
identical coordinates.

## Inputs

`rank_stations(predictions, station_metadata, request)` accepts:

- `predictions`: a pandas DataFrame using the shared `src/evaluation.py` output
  columns. The recommendation module needs `station_id`, `time`, `target_time`,
  `prediction_horizon`, `y_prob`, and `y_pred`.
- `station_metadata`: `dl.load_station_info()` or a DataFrame/list of records
  with `station_id`, `latitude`, and `longitude`.
- `request`: a dictionary with `user_latitude`, `user_longitude`, positive
  `radius_km`, timezone-naive ISO `prediction_timestamp`, and
  `prediction_horizon` (`30`, `40`, or `60`).

`y_prob` is the probability of Class 1 (Available), as specified by
`outputs/tables/final_model_config.json`. `y_pred` is the thresholded binary
prediction used for display; the ranking itself uses `y_prob`.

## Example

```python
import pandas as pd
import sys

sys.path.insert(0, "src")
from recommendation import rank_stations

# `predictions` is the DataFrame produced by the selected model and validated
# against the shared evaluation output contract.
station_metadata = pd.read_csv("outputs/tables/selected_stations.csv")

request = {
    "user_latitude": 22.538613,
    "user_longitude": 114.051136,
    "radius_km": 5.0,
    "prediction_timestamp": "2023-01-15T16:30:00",
    "prediction_horizon": 30,
}

recommendations = rank_stations(predictions, station_metadata, request)
```

When the raw UrbanEV files have been extracted into the `data/` directory as
specified in the project README, station metadata can instead be loaded through
the shared data loader:

```python
import data_loader as dl
station_metadata = dl.load_station_info()
```

## Output

Each returned recommendation contains:

- `rank`
- `station_id`
- `latitude`, `longitude`
- `distance_km`
- `prediction_horizon`
- `availability_probability`
- `predicted_availability`

An empty list is returned when no station has both a matching prediction and a
valid location within the requested radius. Malformed matching predictions or
duplicate station IDs raise `ValueError` rather than silently changing ranks.

## Tests

Install the development requirements and run the unit tests from the repository
root:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests use real coordinates from `outputs/tables/selected_stations.csv`,
including the real pair of distinct station IDs `1790` and `1791` that share a
coordinate pair.

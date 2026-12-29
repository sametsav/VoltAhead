# VoltAhead UI: how it connects to the shared integration contract

The UI (`app/`) follows the **VoltAhead Shared Integration Contract** exactly:

- It builds a **Section 2 request** (`user_latitude`, `user_longitude`, `radius_km`, `prediction_timestamp`, `prediction_horizon`).
- It displays a **Section 5 list** (`rank`, `station_id`, `latitude`, `longitude`, `distance_km`, `prediction_horizon`,
  `availability_probability`, `predicted_availability`). An empty list shows "No recommendations are available".
- It contains no inference, replay, filtering or ranking logic. `app/contract.py` only validates the shapes and the ordering rule.

## Backends

| `VOLTAHEAD_BACKEND` | What runs |
|---|---|
| `mock` | `app/mock_backend.py`: real stations and distances, **placeholder probabilities**. The UI shows a permanent MOCK banner. |
| `real` (default) | The real modules, wired by `app/backend_adapter.py`. There is no silent fallback to the mock. |

Real backend, option A: one function `recommend(request) -> list[dict]`
(`VOLTAHEAD_PIPELINE_ENTRY="module:function"`).

Real backend, option B: the three functions of Section 6, called in the order of the architecture

```text
snapshot    = load_historical_snapshot(prediction_timestamp)             # Samet   VOLTAHEAD_REPLAY_ENTRY
predictions = predict_availability(snapshot, prediction_horizon)         # Zumra   VOLTAHEAD_PREDICT_ENTRY
result      = rank_stations(predictions, station_metadata, request)      # Nehir   VOLTAHEAD_RANK_ENTRY
```

Default module paths: `src.historical_replay`, `src.prediction_integration`, `src.recommendation`.
Station id ties are ordered as in `src/recommendation.py` (numeric by value, then other ids by name).
Station metadata comes from `outputs/tables/selected_stations.csv` (real coordinates, ids as strings such as `"1847"`).

## Run

```bash
python3 -m venv .venv-ui && source .venv-ui/bin/activate
python -m pip install -r requirements.txt
streamlit run app/streamlit_app.py                           # real backend
VOLTAHEAD_BACKEND=mock streamlit run app/streamlit_app.py    # UI only, placeholder probabilities
python -m unittest tests.test_app                            # UI and integration tests
```

The real backend needs two local files that are not committed:

- the dataset CSVs in `data/` (unzip `data/VoltAhead_Dataset.zip` there),
- `outputs/models/random_forest/initial_model.joblib` (SHA-256 in `outputs/tables/final_model_config.json`).
  Load it with the library versions listed in `outputs/tables/random_forest_initial_metadata.json`.

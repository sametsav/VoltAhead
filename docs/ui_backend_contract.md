# VoltAhead UI: how it connects to the shared integration contract

The UI (`app/`) follows the **VoltAhead Shared Integration Contract** exactly:

- It builds a **Section 2 request** (`user_latitude`, `user_longitude`, `radius_km`, `prediction_timestamp`, `prediction_horizon`).
- It displays a **Section 5 list** (`rank`, `station_id`, `latitude`, `longitude`, `distance_km`, `prediction_horizon`,
  `availability_probability`, `predicted_availability`). An empty list shows "No recommendations are available".
- It contains no inference, replay, filtering or ranking logic. `app/contract.py` only validates the shapes and the ordering rule.

## Backends

| `VOLTAHEAD_BACKEND` | What runs |
|---|---|
| `mock` (default) | `app/mock_backend.py`: real stations and distances, **placeholder probabilities**. The UI shows a permanent MOCK banner. |
| `real` | The real modules, wired by `app/backend_adapter.py`. There is no silent fallback to the mock. |

Real backend, option A: one function `recommend(request) -> list[dict]`
(`VOLTAHEAD_PIPELINE_ENTRY="module:function"`).

Real backend, option B: the three functions of Section 6, called in the order of the architecture

```text
snapshot    = load_historical_snapshot(prediction_timestamp)             # Samet   VOLTAHEAD_REPLAY_ENTRY
predictions = predict_availability(snapshot, prediction_horizon)         # Zumra   VOLTAHEAD_PREDICT_ENTRY
result      = rank_stations(predictions, station_metadata, request)      # Nehir   VOLTAHEAD_RANK_ENTRY
```

Default module paths (`src.replay`, `src.prediction`, `src.recommendation`) are placeholders until the team agrees on file names.
Station metadata comes from `outputs/tables/selected_stations.csv` (real coordinates, ids as strings such as `"1847"`).

## Run

```bash
python3 -m venv .venv-ui && source .venv-ui/bin/activate
python -m pip install -r requirements.txt
streamlit run app/streamlit_app.py                           # mock
VOLTAHEAD_BACKEND=real streamlit run app/streamlit_app.py    # real modules
python -m unittest tests.test_app                            # UI tests
```

## Integration points to confirm with the team

1. **Station id format.** Dataset ids are numeric. The UI and the metadata use the string form `"1847"`. All modules must return the same string (not `1847`, not `"station_1847"`).
2. **Module file names** for the three functions (see above).
3. **Valid `prediction_timestamp` range.** The UI allows 2022-12-01 02:00 to 2023-01-21 22:55: the dataset period (`dataset_config.json`) minus the 120-minute lag history and the 60-minute maximum horizon. Samet's replay should confirm or narrow this and must raise an understandable error otherwise.
4. **Random Forest artifact.** `outputs/models/random_forest/initial_model.joblib` and `outputs/tables/final_model_config.json` are not in the repository checkout yet (Nehir's handoff).
5. Section 5 has no charger count and no `target_timestamp`; the UI shows `prediction_timestamp + prediction_horizon` computed from the request.

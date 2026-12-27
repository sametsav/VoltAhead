# VoltAhead — Historical Replay, System Testing & Final Demo
**Owner:** Samet Sav | **Mode:** Offline historical replay, not real-time availability

## 1. Repository inspection and scope

Original base commit: `5b7108a` (final model evaluation merged).
Integration base: `27b07f7` (PR #16 recommendation and PR #17 prediction merged).
The project already contains the shared loader, preprocessing functions, Random
Forest training code, final evaluation configuration and a ZIP of the selected
100 UrbanEV stations. The real prediction and ranking modules are now present; UI integration is separate. The selected model artifact is deliberately
ignored by Git.

| Existing source | Integration use |
|---|---|
| `src/data_loader.py` | Actual 5-minute idle/busy counts and station metadata |
| `src/preprocessing.py` | Shared feature names, horizon list, temporal/lag definitions |
| `outputs/tables/final_model_config.json` | Random Forest Initial, 16 features, Class 1 probability, threshold 0.5, artifact checksum |
| `outputs/tables/training_station_ids.csv` | Existing-station vs unseen-station context |
| `outputs/models/random_forest/initial_model.joblib` | Frozen estimator from team's artifact folder (not committed) |

This branch adds replay, diagnostic functions, tests and a demo harness only.
It does **not** train, optimize, calibrate, replace or modify Random Forest.
It does not own the prediction, ranking or UI implementations.

## 2. Point-in-time workflow

```text
ISO local historical timestamp t
  -> load historical observations from shared loader
  -> exact lookup at t, t-5, t-10, t-15, t-30, t-40, t-60, t-120
  -> check current idle/busy, capacity and all required idle lags
  -> compute hour, weekday, weekend and busy / capacity
  -> return complete station snapshot (no future information)
  -> Zümra: add requested horizon and use the fitted RF pipeline
  -> Nehir: Haversine radius filter + probability ranking
  -> Efe: display results on map in historical replay mode
```

Only lookup keys at or before t are used. Missing observations are excluded,
never replaced with zero, forward-filled or interpolated. Exact timestamps
ensure that gaps do not shift the meaning of a lag. No target, target time,
future idle value, future occupancy or target-based completeness filter is
used when building snapshots. In particular, a station's candidate eligibility
does not depend on whether its future label happens to be recorded.

The archive is read through the same shared loader used in model development.
Metadata is the dataset's static station metadata, assumed valid at historical
prediction time (the archive does not establish when every metadata field was
published). The file has timezone-naive timestamps; treat them as Shenzhen
local time. Snapshot timestamps must be ISO local strings on the 5-minute grid.

## 3. Coordination: exact shared interfaces

```python
from src.historical_replay import load_historical_snapshot, load_station_metadata

observations = load_historical_snapshot("2023-01-16T12:00:00")
metadata = load_station_metadata()
```

`observations` is a pandas DataFrame, one row per valid station, ordered by ID.
It contains `time` (timezone-naive pandas datetime required by the merged
prediction function), `prediction_timestamp` (ISO local string for the replay
contract), followed by the 15
shared features other than `prediction_horizon`. The horizon belongs to the
prediction module's function argument, not the snapshot. The prediction
module should select the existing `FEATURE_COLUMNS` in their exact order
after adding the horizon.

**Important identifier constraint:** UrbanEV station IDs are numeric, and
the fitted Random Forest OneHotEncoder was trained on numeric IDs. Keep
`station_id` numeric inside the input DataFrame and fitted pipeline. Use native Python integer IDs in output dictionaries as well, e.g.
`1847`. Do not add an invented `station_` prefix. The metadata function uses
the same integer identifiers. Coordinate entries come directly from the dataset.
The merged ranking module returns canonical numeric strings, so the demo
harness converts them to native integers at its output boundary. Its ranking
policy and probabilities are unchanged. The UI should accept the team
contract or explicitly normalize the identifier type.

If a station lacks usable coordinates, it may remain a valid prediction
input but is omitted from distance-based station metadata; the ranking module
must not recommend it. If capacity is missing, it cannot enter the snapshot.
The optional `inspect_historical_snapshot(t)` returns observations and
exclusion reasons for UI/debugging. Missing coordinates and capacity are
different failure modes.

For integration use the team signatures **without changing the field names**:

```python
request = {
    "user_latitude": 22.54,
    "user_longitude": 114.05,
    "radius_km": 1.0,
    "prediction_timestamp": "2023-01-16T12:00:00",
    "prediction_horizon": 30,
}
from src.prediction_integration import predict_availability
from src.recommendation import rank_stations
predictions = predict_availability(observations, request["prediction_horizon"])
recommendations = rank_stations(predictions, metadata, request)
```

The merged prediction function returns a DataFrame with `station_id`, `time`,
`target_time`, `prediction_horizon`, `y_pred`, `y_prob`. This is exactly the
input schema of the merged recommendation function. No target label is part of
an inference snapshot. The demo imports these modules by default, and checks
the frozen artifact hash before model loading. A package-relative import was
added to the prediction module (with its existing standalone import retained);
its inference logic was not changed.

## 4. Verified historical scenario

User coordinates use the project's original selection center (22.54, 114.05).
The search radius is a demo input, not an invented station location.
The timestamp is within the held-out January 14–21 period. The scenario
was chosen based on feature coverage and current station status, not future
labels or RF output. It is a functional demonstration, not additional model
selection or an estimate of generalization performance.

| Field | Value |
|---|---|
| Shenzhen local timestamp | 2023-01-16T12:00:00 |
| Radius | 1.0 km |
| Global complete snapshots | 90 of 100 stations |
| Stations geographically within radius | 23 |
| Complete nearby stations | 21 |
| Nearby exclusion: station 1790 | Current observed, missing lag 15/30/40/60/120 min |
| Nearby exclusion: station 1895 | Current idle/busy missing |
| Current fully occupied nearby example | Station 1882, 0 idle, 4 busy |
| Current available nearby example | Station 1847, 5 idle, 1 busy |

| Case | Horizon | Target timestamp | Expected eligible nearby stations |
|---|---:|---|---:|
| DEMO-30 | 30 | 2023-01-16T12:30:00 | 21 |
| DEMO-40 | 40 | 2023-01-16T12:40:00 | 21 |
| DEMO-60 | 60 | 2023-01-16T13:00:00 | 21 |

Additional verified scenarios (all use actual station metadata and complete
historical inputs, inside the held-out period):

| CLI scenario | Shenzhen time | User coordinates | Radius | Nearby / complete |
|---|---|---|---:|---:|
| primary | 2023-01-16T12:00:00 | 22.54, 114.05 | 1 km | 23 / 21 |
| secondary | 2023-01-18T13:10:00 | 22.538613, 114.051136 (actual station 1847) | 0.5 km | 3 / 3 |
| empty-radius | 2023-01-16T12:00:00 | 22.54, 114.05 | 0.01 km | 0 / 0 |

The expected counts are verified from actual inputs and station locations,
not model probabilities or rankings. Those must be produced by the frozen RF
and the actual ranking module at integration time.

## 5. Testing

Run from the repository root, with the shared dependencies installed and
the two CSV files extracted from `data/VoltAhead_Dataset.zip` into `data/`.

```powershell
python -m unittest discover -s tests -p "test_historical_replay.py" -v
python -m scripts.replay_demo --inspect-only --scenario primary
python -m scripts.replay_demo --inspect-only --scenario secondary
python -m scripts.replay_demo --inspect-only --scenario empty-radius
```

| Scenario | Expected behavior |
|---|---|
| Actual 30/40/60 feature input | All 15 historical features present; horizon appended by prediction |
| Remove every record strictly after t | Identical snapshot and exclusions |
| Actual missing current occupancy, ID 1895 | Excluded; not interpreted as zero |
| Actual missing lag features, ID 1790 | Excluded; not filled |
| Actual occupied station ID 1882 | Valid input including zero idle |
| Remove existing coordinate/capacity fields from a copy | Invalid coordinate absent from ranking metadata; missing capacity excludes station |
| Radius 0.01 km at same center | No stations; empty list after actual ranking |
| Unsupported horizon 45 | Understandable validation error |
| Invalid timestamp/grid/radius/coordinates | Understandable validation error |
| Earliest timestamp without sufficient lag history | Empty snapshot, no prediction/ranking call |
| Repeat same snapshot | Identical DataFrame |
| Shared preprocessing parity | Recomputed temporal, current, and lag features match shared functions |

Nehir owns the original Random Forest Initial artifact handoff, including
SHA-256 and reload validation. Samet does not recreate the file or change
the configuration. Once the verified file is provided in
`outputs/models/random_forest/initial_model.joblib`, the replay/model compatibility
test can run independently of prediction and ranking modules:

```powershell
python -m unittest discover -s tests -p "test_replay_model_compatibility.py" -v
```

This checks the frozen fitted pipeline, feature order and probability
consistency on the actual historical snapshots at all three horizons.

With the merged components and verified artifact, use the matching model
environment from saved metadata and run the replay integration gate.

```powershell
# Final gate must fail, rather than skip, if prerequisites are absent:
$env:VOLTAHEAD_REQUIRE_INTEGRATION = "1"
python -m unittest discover -s tests -p "test_replay*.py" -v
python -m unittest discover -s tests -p "test_historical_replay.py" -v
python -m scripts.replay_demo --scenario primary
```

Two interface smoke tests use the actual merged modules to validate incorrect
inputs and the empty-snapshot path without requiring a model. Full model
integration tests verify the artifact's documented SHA-256, exact
prediction and recommendation fields, integer station IDs, complete prediction
coverage, target timestamps, finite probabilities in [0,1], agreement with
the frozen artifact's direct predict_proba output, 0.5 threshold consistency,
Haversine filtering, deterministic tie-breaking, repeated outputs, empty
radius, invalid horizons and missing metadata. The tests skip explicitly if
any required module or artifact is absent; a skip is **not** a successful
model inference test. No artificial predictions are supplied as model output.

## 6. Final demo sequence

1. Start in **Historical Replay** mode and clearly label the archival timestamp.
2. Select center 22.54 / 114.05, radius 1 km, horizon 30 min.
3. Explain that there are 23 geographic candidates and 21 complete historical
   feature rows; show why two are excluded.
4. Run actual prediction and recommendation modules, display ranked results
   and probability percentages. Do not show measured future availability as
   if it were a prediction.
5. Switch to 40 and 60 minutes; demonstrate updated target times and ranking.
6. Set 0.01 km to demonstrate a valid empty recommendation result and an
   understandable message.
7. Repeat the original input to show reproducibility.

If future true occupancy is shown, reveal it only **after** prediction as an
optional historical comparison, separately from the recommendation inputs.
The demonstration should not be described as a live service or additional
held-out accuracy evaluation.

## 7. Known limitations

- Only recorded UrbanEV observations from the selected 100 Shenzhen stations;
  the archived date range is Dec 1, 2022–Feb 28, 2023. Final evaluation used
  Dec 1–Jan 21, 2023; later archive dates are not validated by held-out testing.
- Missing observations can prevent prediction, including during data gaps.
- Only 30, 40 and 60 minute horizons. Geographic distance is straight-line,
  not route travel time. No live charger feed, reservation or navigation.
- Static station metadata is assumed valid during the historical replay period.
- Unseen-station predictive generalization has not been established.
- Probability means at least one charger available at target time; it is not
  a reservation, guarantee or number of available chargers.
- Real inference/ranking/UI validation depends on the other team members'
  implementation and the exact frozen model artifact.

## 8. Verification at implementation time

Executed against the repository's shared ZIP extracted by the authoring
environment, with Python 3.12.16, pandas 2.2.3, NumPy 2.3.5, and
scikit-learn 1.8.0:

- 16 historical replay tests passed (including real UrbanEV rows, revised
  integer identifiers, different locations and separate missing-metadata
  fault injection).
- 1 frozen configuration compatibility test passed.
- 13 pre-existing evaluation tests passed unchanged (30 executed and passed).
- Two test classes skipped: model compatibility needs the original artifact,
  and end-to-end needs the artifact (prediction/recommendation were not yet merged).
- All three inspect-only demo scenarios ran successfully. No model
  probabilities were generated. Strict final integration mode intentionally
  fails until the missing prerequisites are supplied.

The original RF was saved with a different software environment, documented
in `outputs/tables/random_forest_initial_metadata.json`. Match that
environment for the actual model deserialization/inference checks.

### Integration update after PR #16 and #17

Rechecked against main commit `27b07f7` using the actual shared dataset:
16 historical replay tests, 2 merged-module interface tests, 1 frozen
configuration test and 13 existing evaluation tests passed (32 total).
All three inspect-only scenarios reproduced the documented coverage counts.
The full demo fails with a clear missing-artifact message in this environment.
Two model-dependent test classes remain skipped because the original
`initial_model.joblib` has not been supplied here. Strict integration and
the UI demonstration are not yet verified; no probability results are claimed.

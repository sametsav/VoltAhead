"""Tests on actual project UrbanEV observations; no fabricated predictions."""

import unittest

import numpy as np
import pandas as pd

from scripts.replay_demo import (DEMO_REQUEST, SECONDARY_REQUEST, SCENARIOS,
                                 inspect_request_coverage, run_demo_request, validate_request)
from src import data_loader as dl
from src.historical_replay import (
    HistoricalReplay,
    SNAPSHOT_COLUMNS,
    SNAPSHOT_FEATURE_COLUMNS,
    load_historical_snapshot,
    validate_prediction_timestamp,
)
from src.preprocessing import (
    FEATURE_COLUMNS, LAG_INTERVALS, create_temporal_features,
    create_station_features, create_lag_features,
)

TIME = DEMO_REQUEST["prediction_timestamp"]


class TestReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Fail clearly rather than silently testing invented observations.
        cls.raw = dl.load_data(columns=["idle", "busy"], reindex=False)
        cls.info = dl.load_station_info()
        cls.replay = HistoricalReplay(cls.raw, cls.info)
        cls.snapshot = cls.replay.snapshot(TIME)

    def test_contract_and_actual_coverage(self):
        x = load_historical_snapshot(TIME)
        self.assertEqual(x.columns.tolist(), SNAPSHOT_COLUMNS)
        self.assertEqual(len(x), 90)
        self.assertEqual(len(self.snapshot.skipped), 10)
        self.assertEqual(len(self.replay.station_metadata()), 100)
        self.assertTrue(x.station_id.is_unique)
        self.assertTrue(x[SNAPSHOT_FEATURE_COLUMNS].notna().all().all())
        self.assertEqual(x.prediction_timestamp.unique().tolist(), [TIME])
        self.assertTrue(x.time.eq(pd.Timestamp(TIME)).all())
        self.assertIsNone(x.time.dt.tz)
        self.assertFalse({"target", "target_time", "future_idle", "prediction_horizon"} & set(x))
        self.assertTrue(np.allclose(x.current_idle + x.current_busy, x.station_capacity))
        for horizon in (30, 40, 60):
            model_x = x.assign(prediction_horizon=horizon)[FEATURE_COLUMNS]
            self.assertEqual(model_x.shape, (90, 16))
            self.assertTrue(model_x.prediction_horizon.eq(horizon).all())

    def test_exact_real_current_and_lags(self):
        t = pd.Timestamp(TIME)
        for row in self.snapshot.observations.itertuples():
            actual = self.raw.loc[(row.station_id, t)]
            self.assertEqual(row.current_idle, actual.idle)
            self.assertEqual(row.current_busy, actual.busy)
            self.assertAlmostEqual(row.occupancy_rate, actual.busy / row.station_capacity)
            for lag in LAG_INTERVALS:
                real = self.raw.loc[(row.station_id, t - pd.Timedelta(minutes=lag)), "idle"]
                self.assertEqual(getattr(row, f"idle_lag_{lag}"), real)

    def test_shared_preprocessing_parity(self):
        t = pd.Timestamp(TIME)
        ids = self.snapshot.observations.station_id.tolist()
        grid = pd.date_range(t - pd.Timedelta(minutes=120), t, freq="5min")
        keys = pd.MultiIndex.from_product([ids, grid], names=["station_id", "time"])
        base = self.raw.reindex(keys).copy()
        base["charge_count"] = (
            self.info.set_index("station_id").charge_count
            .reindex(base.index.get_level_values("station_id")).to_numpy()
        )
        base = create_temporal_features(base)
        base = create_station_features(base)
        base = create_lag_features(base)
        reference = base.xs(t, level="time").reset_index()[SNAPSHOT_FEATURE_COLUMNS]
        pd.testing.assert_frame_equal(
            self.snapshot.observations[SNAPSHOT_FEATURE_COLUMNS],
            reference, check_dtype=False, atol=1e-7, rtol=1e-7,
        )

    def test_future_rows_removed_snapshot_unchanged(self):
        t = pd.Timestamp(TIME)
        past = self.raw.loc[self.raw.index.get_level_values("time") <= t]
        truncated = HistoricalReplay(past, self.info).snapshot(TIME)
        pd.testing.assert_frame_equal(self.snapshot.observations, truncated.observations)
        pd.testing.assert_frame_equal(self.snapshot.skipped, truncated.skipped)

    def test_real_missing_current_not_zero(self):
        x = self.snapshot.observations
        t = pd.Timestamp(TIME)
        self.assertTrue(pd.isna(self.raw.loc[(1895, t), "idle"]))
        self.assertNotIn(1895, x.station_id.tolist())
        skipped = self.snapshot.skipped.set_index("station_id")
        self.assertEqual(skipped.loc[1895, "reason"], "missing_current_observation")

    def test_real_missing_lags_not_imputed(self):
        t = pd.Timestamp(TIME)
        self.assertTrue(np.isfinite(self.raw.loc[(1790, t), "idle"]))
        self.assertTrue(pd.isna(self.raw.loc[(1790, t - pd.Timedelta(minutes=120)), "idle"]))
        self.assertNotIn(1790, self.snapshot.observations.station_id.tolist())
        reason = self.snapshot.skipped.set_index("station_id").loc[1790, "reason"]
        self.assertEqual(reason, "missing_lag_features:15,30,40,60,120")

    def test_real_fully_occupied_is_valid(self):
        occupied = self.snapshot.observations.set_index("station_id").loc[1882]
        self.assertEqual(occupied.current_idle, 0)
        self.assertEqual(occupied.occupancy_rate, 1)

    def test_station_metadata_missing_coordinates_and_capacity(self):
        # Fault injection: remove existing metadata fields from copies, without
        # making up replacement observations or coordinates.
        info = self.info.copy()
        info.loc[info.station_id == 1847, "latitude"] = np.nan
        info.loc[info.station_id == 1848, "charge_count"] = np.nan
        replay = HistoricalReplay(self.raw, info)
        snapshot = replay.snapshot(TIME)
        self.assertIn(1847, snapshot.observations.station_id.tolist())
        self.assertNotIn(1847, [m["station_id"] for m in replay.station_metadata()])
        self.assertNotIn(1848, snapshot.observations.station_id.tolist())
        self.assertEqual(
            snapshot.skipped.set_index("station_id").loc[1848, "reason"],
            "missing_or_invalid_capacity",
        )
        # A missing metadata row must not silently disappear.
        missing = HistoricalReplay(self.raw, self.info[self.info.station_id != 1847])
        self.assertNotIn(1847, missing.snapshot(TIME).observations.station_id.tolist())

    def test_metadata_ids_and_coordinates_from_urban_ev(self):
        by_id = self.info.set_index("station_id")
        for station in self.replay.station_metadata():
            self.assertIs(type(station["station_id"]), int)
            raw = by_id.loc[int(station["station_id"])]
            self.assertEqual(station["latitude"], raw.latitude)
            self.assertEqual(station["longitude"], raw.longitude)

    def test_invalid_timestamp(self):
        for t in ("2023-01-16T12:01:00", "2023-01-16T12:00:00+08:00",
                  "2023-01-16 12:00:00", "2022-11-30T12:00:00", "2023-02-30T12:00:00"):
            with self.subTest(t=t):
                with self.assertRaises(ValueError):
                    validate_prediction_timestamp(t)

    def test_invalid_request(self):
        for change in ({"prediction_horizon": 45}, {"prediction_horizon": "30"},
                       {"radius_km": 0}, {"radius_km": float("nan")},
                       {"user_latitude": 91}, {"user_longitude": 181}):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    validate_request({**DEMO_REQUEST, **change})

    def test_verified_nearby_demo_coverage(self):
        # Independent distance check against the actual station metadata.
        lat = np.radians(self.info.latitude.to_numpy())
        lon = np.radians(self.info.longitude.to_numpy())
        lat0 = np.radians(DEMO_REQUEST["user_latitude"])
        lon0 = np.radians(DEMO_REQUEST["user_longitude"])
        a = (np.sin((lat - lat0) / 2) ** 2
             + np.cos(lat0) * np.cos(lat) * np.sin((lon - lon0) / 2) ** 2)
        distance = 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        nearby = set(self.info.loc[distance <= 1.0, "station_id"])
        valid_ids = set(self.snapshot.observations.station_id)
        self.assertEqual(len(nearby), 23)
        self.assertEqual(len(nearby & valid_ids), 21)
        self.assertEqual(nearby - valid_ids, {1790, 1895})
        self.assertFalse((distance <= 0.01).any())

    def test_secondary_location_and_timestamp(self):
        # Different actual location, radius and historical timestamp.
        metadata = next(m for m in self.replay.station_metadata() if m["station_id"] == 1847)
        self.assertEqual(SECONDARY_REQUEST["user_latitude"], metadata["latitude"])
        self.assertEqual(SECONDARY_REQUEST["user_longitude"], metadata["longitude"])
        for horizon in (30, 40, 60):
            coverage = inspect_request_coverage({**SECONDARY_REQUEST, "prediction_horizon": horizon})
            self.assertEqual(coverage["nearby"], 3)
            self.assertEqual(coverage["eligible"], 3)
            self.assertEqual(coverage["excluded_station_ids"], [])

    def test_empty_radius_real_coverage(self):
        coverage = inspect_request_coverage(SCENARIOS["empty-radius"])
        self.assertEqual(coverage["nearby"], 0)
        self.assertEqual(coverage["eligible"], 0)
        # The replay itself still provides the real full-region snapshot.
        self.assertEqual(coverage["total_valid"], 90)

    def test_no_complete_early_snapshot(self):
        earliest = dl.START.isoformat()
        self.assertTrue(self.replay.snapshot(earliest).observations.empty)

        def should_not_be_called(*args):
            self.fail("No model/ranking call is allowed for empty inputs.")

        self.assertEqual(
            run_demo_request(
                {**DEMO_REQUEST, "prediction_timestamp": earliest},
                should_not_be_called, should_not_be_called,
            ),
            [],
        )

    def test_repeated_snapshot_consistency(self):
        pd.testing.assert_frame_equal(
            self.snapshot.observations, self.replay.snapshot(TIME).observations
        )


if __name__ == "__main__":
    unittest.main()

"""Tests for the VoltAhead UI layer (shared integration contract, Sections 2 and 5)."""

import copy
import os
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from app import mock_backend
from app.backend_adapter import BackendUnavailable, default_replay_window, get_backend
from app.contract import ContractError, build_request, parse_recommendations, target_time
from app.stations import load_station_metadata, load_stations, station_area_center

TS = datetime(2023, 1, 15, 16, 30)


def make_request(**kw):
    lat, lon = station_area_center(load_stations())
    base = dict(user_latitude=lat, user_longitude=lon, radius_km=1.0, prediction_timestamp=TS, prediction_horizon=30)
    base.update(kw)
    return build_request(**base)


class TestRequest(unittest.TestCase):
    def test_request_has_exactly_the_contract_fields(self):
        self.assertEqual(sorted(make_request()), sorted(
            ["user_latitude", "user_longitude", "radius_km", "prediction_timestamp", "prediction_horizon"]))
        self.assertEqual(make_request()["prediction_timestamp"], "2023-01-15T16:30:00")

    def test_invalid_inputs_have_understandable_errors(self):
        for kw in ({"prediction_horizon": 45}, {"radius_km": 0}, {"user_latitude": 95}, {"user_longitude": 200}):
            with self.assertRaises(ContractError):
                make_request(**kw)

    def test_target_time(self):
        self.assertEqual(target_time(make_request(prediction_horizon=40)), datetime(2023, 1, 15, 17, 10))


class TestRecommendationValidation(unittest.TestCase):
    def setUp(self):
        self.request = make_request(radius_km=3.0)
        self.raw = mock_backend.recommend(self.request)

    def test_valid_list_parses(self):
        self.assertTrue(parse_recommendations(self.raw, self.request))

    def test_empty_list_is_valid(self):
        self.assertEqual(parse_recommendations([], self.request), [])

    def test_missing_field_rejected(self):
        bad = copy.deepcopy(self.raw)
        del bad[0]["availability_probability"]
        with self.assertRaises(ContractError):
            parse_recommendations(bad, self.request)

    def test_probability_out_of_range_rejected(self):
        bad = copy.deepcopy(self.raw)
        bad[0]["availability_probability"] = 1.2
        with self.assertRaises(ContractError):
            parse_recommendations(bad, self.request)

    def test_wrong_order_rejected(self):
        bad = copy.deepcopy(self.raw)
        bad[0]["availability_probability"], bad[-1]["availability_probability"] = 0.01, 0.99
        with self.assertRaises(ContractError):
            parse_recommendations(bad, self.request)

    def test_outside_radius_and_horizon_mismatch_rejected(self):
        bad = copy.deepcopy(self.raw)
        bad[0]["distance_km"] = 99.0
        with self.assertRaises(ContractError):
            parse_recommendations(bad, self.request)
        bad = copy.deepcopy(self.raw)
        bad[0]["prediction_horizon"] = 60
        with self.assertRaises(ContractError):
            parse_recommendations(bad, self.request)

    def test_not_a_list_rejected(self):
        with self.assertRaises(ContractError):
            parse_recommendations({"status": "ok"}, self.request)


class TestMockBackend(unittest.TestCase):
    def test_follows_section_5_with_real_station_data(self):
        meta = {s["station_id"]: s for s in load_station_metadata()}
        request = make_request(radius_km=2.0)
        recs = mock_backend.recommend(request)
        self.assertTrue(recs)
        for r in recs:
            self.assertEqual(sorted(r), sorted(["rank", "station_id", "latitude", "longitude", "distance_km",
                                                "prediction_horizon", "availability_probability", "predicted_availability"]))
            self.assertLessEqual(r["distance_km"], 2.0)
            self.assertEqual(r["latitude"], meta[r["station_id"]]["latitude"])

    def test_deterministic_and_labelled_mock(self):
        b = get_backend("mock")
        self.assertEqual(b.label, "MOCK")
        self.assertEqual(b.recommend(make_request()), b.recommend(make_request()))

    def test_far_location_gives_empty_list(self):
        self.assertEqual(mock_backend.recommend(make_request(user_latitude=40.0, user_longitude=116.0)), [])


class TestAdapter(unittest.TestCase):
    def test_missing_real_modules_are_an_error_not_a_fallback(self):
        with mock.patch.dict(os.environ, {"VOLTAHEAD_PIPELINE_ENTRY": "no_such_module_xyz:recommend"}):
            with self.assertRaises(BackendUnavailable):
                get_backend("real")

    def test_real_pipeline_is_wired_replay_predict_rank(self):
        calls = []
        def replay(ts): calls.append(("replay", ts)); return "SNAPSHOT"
        def predict(obs, h): calls.append(("predict", obs, h)); return ["PRED"]
        def rank(preds, stations, request): calls.append(("rank", preds, len(stations))); return []
        from app import backend_adapter as ba
        fn = ba._compose(replay, predict, rank)
        self.assertEqual(fn(make_request()), [])
        self.assertEqual(calls, [("replay", "2023-01-15T16:30:00"), ("predict", "SNAPSHOT", 30), ("rank", ["PRED"], 100)])

    def test_replay_window_is_inside_dataset_period(self):
        start, end = default_replay_window()
        self.assertEqual(start, datetime(2022, 12, 1, 2, 0))
        self.assertEqual(end, datetime(2023, 1, 21, 22, 55))


class TestStreamlitPage(unittest.TestCase):
    def run_app(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"), default_timeout=30)
        at.run()
        return at

    def test_start_page_has_replay_notice(self):
        at = self.run_app()
        self.assertFalse(at.exception)
        self.assertTrue(any("historical data" in i.value.lower() for i in at.sidebar.info))

    def test_search_shows_mock_and_replay_banners_and_table(self):
        at = self.run_app()
        at.sidebar.slider[0].set_value(3.0)
        at.sidebar.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("MOCK DATA" in e.value for e in at.error))
        self.assertTrue(any("not real-time" in i.value.lower() for i in at.info))
        self.assertTrue(len(at.dataframe) >= 1)

    def test_no_results_message(self):
        at = self.run_app()
        at.sidebar.number_input[0].set_value(40.0)
        at.sidebar.number_input[1].set_value(116.0)
        at.sidebar.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("No recommendations are available" in w.value for w in at.warning))


if __name__ == "__main__":
    unittest.main()

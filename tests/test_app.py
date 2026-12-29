"""Tests for the VoltAhead UI layer (shared integration contract, Sections 2 and 5)."""

import copy
import os
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from app import mock_backend
from app.backend_adapter import BackendUnavailable, default_replay_window, get_backend
from app.contract import ContractError, station_sort_key, build_request, parse_recommendations, target_time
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
        import streamlit as st
        from streamlit.testing.v1 import AppTest

        st.cache_resource.clear()

        env = mock.patch.dict(
            os.environ,
            {"VOLTAHEAD_BACKEND": "mock"}
        )
        env.start()

        self.addCleanup(env.stop)
        self.addCleanup(st.cache_resource.clear)

        at = AppTest.from_file(
            str(
                Path(__file__).resolve().parents[1]
                / "app"
                / "streamlit_app.py"
            ),
            default_timeout=30,
        )

        at.run()
        return at

    def test_start_page_has_replay_notice(self):
        at = self.run_app()

        self.assertFalse(at.exception)

        text = " ".join(
            item.value for item in at.markdown
        ).lower()

        self.assertIn("historical", text)
        self.assertIn("not live", text)

    def test_search_shows_mock_and_replay_banners_and_table(self):
        at = self.run_app()

        at.slider[0].set_value(3.0)
        at.button[0].click().run()

        self.assertFalse(at.exception)

        self.assertTrue(
            any(
                "mock mode" in item.value.lower()
                for item in at.warning
            )
        )

        text = " ".join(
            item.value for item in at.markdown
        ).lower()

        self.assertIn("stations found", text)
        self.assertIn("predicted availability", text)

    def test_no_results_message(self):
        at = self.run_app()

        at.selectbox[0].set_value(
            "Enter Coordinates"
        ).run()

        at.number_input[0].set_value(40.0)
        at.number_input[1].set_value(116.0)

        at.button[0].click().run()

        self.assertFalse(at.exception)

        self.assertTrue(
            any(
                "no recommendations" in item.value.lower()
                for item in at.warning
            )
        )


def rec(rank, station_id, **kw):
    base = dict(rank=rank, station_id=station_id, latitude=22.5, longitude=114.0, distance_km=0.5,
                prediction_horizon=30, availability_probability=0.9, predicted_availability=1)
    base.update(kw)
    return base


class TestTieBreak(unittest.TestCase):
    """Equal probability and distance: the station id decides, exactly as in src/recommendation.py."""

    def test_numeric_then_nonnumeric_ids(self):
        ids = ["2", "10", "A7", "b1"]
        parsed = parse_recommendations([rec(i, s) for i, s in enumerate(ids, 1)], make_request())
        self.assertEqual([r.station_id for r in parsed], ids)
        with self.assertRaises(ContractError):
            parse_recommendations([rec(1, "10"), rec(2, "2")], make_request())

    def test_ui_key_matches_recommendation_module(self):
        from src.recommendation import _station_sort_key
        ids = ["10", "2", "b1", "A7", "007", "-3", "1847"]
        self.assertEqual(sorted(ids, key=station_sort_key), sorted(ids, key=_station_sort_key))

    def test_missing_coordinates_rejected(self):
        for value in (None, float("nan")):
            with self.assertRaises(ContractError):
                parse_recommendations([rec(1, "2", latitude=value)], make_request())


class TestDefaultModules(unittest.TestCase):
    def test_default_paths_load_and_backend_is_real(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_backend().label, "REAL")


def _real_files_missing() -> str:
    from src import data_loader as dl
    from src.prediction_integration import MODEL_PATH
    if not MODEL_PATH.is_file():
        return f"Random Forest artifact not found: {MODEL_PATH}"
    try:
        dl.get_data_root()
    except FileNotFoundError:
        return "UrbanEV CSV files not found"
    return ""


class TestRealBackend(unittest.TestCase):
    """Real historical data and the original model; skipped when the local files are absent."""

    def setUp(self):
        reason = _real_files_missing()
        if reason:
            self.skipTest(reason)

    def test_all_horizons(self):
        backend = get_backend("real")
        for horizon in (30, 40, 60):
            request = make_request(radius_km=3.0, prediction_horizon=horizon)
            recs = backend.recommend(request)  # validates radius filtering and ordering
            self.assertTrue(recs)

    
    def test_app_shows_real_results(self):
        import streamlit as st
        from streamlit.testing.v1 import AppTest

        st.cache_resource.clear()

        with mock.patch.dict(
            os.environ,
            {"VOLTAHEAD_BACKEND": "real"}
        ):
            at = AppTest.from_file(
                str(
                    Path(__file__).resolve().parents[1]
                    / "app"
                    / "streamlit_app.py"
                ),
                default_timeout=120,
            )

            at.run()
            at.slider[0].set_value(3.0)
            at.button[0].click().run()

        st.cache_resource.clear()

        self.assertFalse(at.exception)
        self.assertFalse(at.error)

        text = " ".join(
            item.value for item in at.markdown
        ).lower()

        self.assertIn("stations found", text)
        self.assertIn("predicted availability", text)



if __name__ == "__main__":
    unittest.main()

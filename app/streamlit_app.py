"""VoltAhead - EV charging station recommendation (university prototype).

Run from the repository root:   streamlit run app/streamlit_app.py
UI development without model:   VOLTAHEAD_BACKEND=mock streamlit run app/streamlit_app.py

This file only collects inputs and renders a validated backend response.
It contains no model inference, filtering by radius or ranking logic.
"""
from __future__ import annotations

import sys
from datetime import datetime, time, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import pydeck as pdk
import streamlit as st

from app.backend_adapter import Backend, BackendUnavailable, get_backend
from app.contract import ContractError, Recommendation, VALID_HORIZONS, build_request, target_time
from app.stations import load_stations, station_area_center

st.set_page_config(page_title="VoltAhead", page_icon="⚡", layout="wide")

CUSTOM = "Custom coordinates"
CENTER = "Centre of the station area (computed)"


def probability_color(p: float) -> list[int]:
    """Red (low) -> amber -> green (high) for availability probability."""
    if p >= 0.8:
        return [22, 163, 74, 220]
    if p >= 0.6:
        return [234, 179, 8, 220]
    return [220, 38, 38, 220]


@st.cache_data
def _stations() -> pd.DataFrame:
    return load_stations()


@st.cache_resource
def _backend() -> Backend:
    return get_backend()


def _apply_preset() -> None:
    choice = st.session_state["preset"]
    df = _stations()
    if choice == CENTER:
        lat, lon = station_area_center(df)
    elif choice.startswith("Near station "):
        row = df[df["station_id"] == choice.removeprefix("Near station ")].iloc[0]
        lat, lon = float(row["latitude"]), float(row["longitude"])
    else:
        return
    st.session_state["lat"], st.session_state["lon"] = round(lat, 6), round(lon, 6)


def _init_state() -> None:
    if "lat" not in st.session_state:
        lat, lon = station_area_center(_stations())
        st.session_state.update(lat=round(lat, 6), lon=round(lon, 6), preset=CENTER)


def sidebar(backend: Backend) -> tuple[dict | None, bool]:
    st.sidebar.title("⚡ VoltAhead")
    st.sidebar.caption("Will a charger still be free when you arrive?")
    badge = "🟥 MOCK backend (placeholder data)" if backend.label == "MOCK" else "🟩 REAL backend"
    st.sidebar.markdown(f"**{badge}**")

    st.sidebar.subheader("1. Location")
    ids = sorted(_stations()["station_id"], key=int)
    st.sidebar.selectbox("Start from", [CENTER, CUSTOM] + [f"Near station {i}" for i in ids],
                         key="preset", on_change=_apply_preset)
    st.sidebar.number_input("Latitude", -90.0, 90.0, key="lat", format="%.6f", step=0.001)
    st.sidebar.number_input("Longitude", -180.0, 180.0, key="lon", format="%.6f", step=0.001)

    st.sidebar.subheader("2. Search radius")
    radius = st.sidebar.slider("Radius (km)", 0.2, 10.0, 1.0, 0.1)

    st.sidebar.subheader("3. Prediction horizon")
    horizon = st.sidebar.radio("Availability in", VALID_HORIZONS, index=0, horizontal=True,
                               format_func=lambda m: f"{m} min")

    st.sidebar.subheader("4. Historical moment")
    start, end = backend.replay_window()
    day = st.sidebar.date_input("Date", value=start.date() + timedelta(days=44), min_value=start.date(),
                                max_value=end.date())
    t = st.sidebar.time_input("Time", value=time(16, 30), step=300)
    when = datetime.combine(day, t)
    st.sidebar.caption(f"Available data: {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M}")

    st.sidebar.info("Offline **historical replay** prototype on recorded **historical data**. Not a live charging station service.")
    run = st.sidebar.button("Find stations", type="primary", width="stretch")
    try:
        request = build_request(st.session_state["lat"], st.session_state["lon"], radius, when, int(horizon))
        if not start <= when <= end:
            raise ContractError(f"Choose a time between {start:%Y-%m-%d %H:%M} and {end:%Y-%m-%d %H:%M}.")
    except ContractError as exc:
        st.sidebar.error(str(exc))
        return None, False
    return request, run


def banners(request: dict, backend: Backend) -> None:
    if backend.label == "MOCK":
        st.error("**MOCK DATA.** Station locations and distances are real, but the availability "
                 "probabilities are placeholders, not model output. Do not interpret them.")
    ts = datetime.fromisoformat(request["prediction_timestamp"])
    st.info(f"**Historical replay, not real-time.** The prediction is made as if the current time were "
            f"{ts:%Y-%m-%d %H:%M}, using recorded data. It refers to {target_time(request):%Y-%m-%d %H:%M} "
            f"({request['prediction_horizon']} min later).")


def results_table(recs: list[Recommendation], horizon: int) -> pd.DataFrame:
    return pd.DataFrame([{
        "Rank": r.rank, "Station": r.station_id, "Distance (km)": r.distance_km,
        f"P(available in {horizon} min)": r.availability_probability,
        "Predicted": "Available" if r.predicted_availability == 1 else "Unavailable",
    } for r in recs])


def render_map(request: dict, recs: list[Recommendation]) -> None:
    lat, lon, radius = request["user_latitude"], request["user_longitude"], request["radius_km"]
    centre = pd.DataFrame([{"latitude": lat, "longitude": lon, "name": "Search location", "detail": ""}])
    layers = [
        pdk.Layer("ScatterplotLayer", centre, get_position="[longitude, latitude]", get_radius=radius * 1000,
                  get_fill_color=[37, 99, 235, 25], get_line_color=[37, 99, 235, 200], stroked=True,
                  line_width_min_pixels=2, pickable=False),
        pdk.Layer("ScatterplotLayer", centre, get_position="[longitude, latitude]", get_radius=40,
                  get_fill_color=[37, 99, 235, 255], radius_min_pixels=7, pickable=True),
    ]
    if recs:
        pts = pd.DataFrame([{
            "latitude": r.latitude, "longitude": r.longitude, "name": f"#{r.rank}  Station {r.station_id}",
            "detail": f"{r.distance_km:.2f} km away, P(available) {r.availability_probability:.0%}",
            "label": str(r.rank),
            "color": probability_color(r.availability_probability),
        } for r in recs])
        layers.append(pdk.Layer("ScatterplotLayer", pts, get_position="[longitude, latitude]", get_fill_color="color",
                                get_line_color=[255, 255, 255, 255], stroked=True, line_width_min_pixels=2,
                                get_radius=30, radius_min_pixels=12, radius_max_pixels=20, pickable=True))
        layers.append(pdk.Layer("TextLayer", pts, get_position="[longitude, latitude]", get_text="label", get_size=14,
                                get_color=[255, 255, 255, 255], get_text_anchor="'middle'",
                                get_alignment_baseline="'center'", pickable=False))
    zoom = 14 if radius <= 0.6 else 13 if radius <= 1.2 else 12 if radius <= 2.5 else 11 if radius <= 5 else 10
    deck = pdk.Deck(layers=layers, initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom),
                    tooltip={"html": "<b>{name}</b><br/>{detail}"}, map_style="light", height=520)
    st.pydeck_chart(deck, width="stretch")
    st.caption("🔵 search location and radius   🟢 P ≥ 80%   🟡 60–80%   🔴 < 60%   (numbers = rank)")


def main() -> None:
    _init_state()
    try:
        backend = _backend()
    except BackendUnavailable as exc:
        st.title("⚡ VoltAhead")
        st.error(f"Backend not available: {exc}")
        st.stop()

    request, run = sidebar(backend)
    st.title("Find a charging station that will still be free")
    st.write("Stations are ranked by the predicted probability that **at least one charger is available** "
             "when you arrive.")

    if run and request is not None:
        try:
            st.session_state["result"] = (request, backend.recommend(request))
            st.session_state.pop("error", None)
        except ContractError as exc:
            st.session_state["error"] = f"Invalid input or backend response: {exc}"
        except Exception as exc:  # backend failure must be visible, never replaced by fake data
            st.session_state["error"] = f"The backend failed: {exc}"

    if "error" in st.session_state:
        st.error(st.session_state["error"])
        return
    if "result" not in st.session_state:
        st.info("Choose a location, radius, horizon and historical moment in the sidebar, then press **Find stations**.")
        return

    req, recs = st.session_state["result"]
    banners(req, backend)
    if not recs:
        st.warning("No recommendations are available: no charging station with usable historical data lies within "
                   f"{req['radius_km']:.1f} km of this location at this time. Try a larger radius, "
                   "a different location or another historical moment.")
    left, right = st.columns([4, 5], gap="large")
    with left:
        render_map(req, recs)
    with right:
        if recs:
            horizon = req["prediction_horizon"]
            st.subheader(f"{len(recs)} recommended stations")
            col = f"P(available in {horizon} min)"
            st.dataframe(results_table(recs, horizon), hide_index=True, width="stretch",
                         height=min(36 * (len(recs) + 1) + 4, 520),
                         column_config={col: st.column_config.ProgressColumn(col, min_value=0.0, max_value=1.0, format="percent")})
            top = recs[0]
            st.success(f"Best option: station **{top.station_id}**, {top.distance_km:.2f} km away, "
                       f"{top.availability_probability:.0%} chance of a free charger in {horizon} min.")


main()

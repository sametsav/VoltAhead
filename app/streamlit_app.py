"""VoltAhead — EV charging station recommendation dashboard.

Run from project root:
    python -m streamlit run app/streamlit_app.py

Optional UI-only demo:
    VOLTAHEAD_BACKEND=mock python -m streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import html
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

st.set_page_config(page_title="VoltAhead | Charging Stations", page_icon="⚡", layout="wide", initial_sidebar_state="collapsed")

CENTER = "Station Area Center"
CUSTOM = "Enter Coordinates"


def apply_style() -> None:
    st.markdown("""
    <style>
      :root { --navy:#102b54; --blue:#1265e8; --line:#dde6f0; --muted:#627793; --mint:#099d83; }
      .stApp { background: #fbfcff; }
      .block-container { max-width: 1740px; padding-top: 3.4rem; padding-bottom: 1.5rem; }
      #MainMenu { visibility:hidden; }
      h1,h2,h3 { color:var(--navy); letter-spacing:-0.025em; }
      .va-header { display:flex; align-items:center; justify-content:space-between; padding: 0.55rem 0.25rem 0.85rem; border-top:5px solid var(--blue); background:#fff; }
      .va-logo-wrap { display:flex; align-items:center; gap:.65rem; }
      .va-logo-icon { width:28px; height:28px; flex-shrink:0; }
      .va-logo-text { color:var(--navy); font-size:1.9rem; font-weight:850; letter-spacing:-.04em; line-height:1.15; }
      .va-status { background:#e9f2ff; color:#1a4a95; border-radius:16px; padding:0.6rem 1rem; font-weight:650; font-size:.85rem; }
      .va-hero { border-top:1px solid #e9eef6; border-bottom:1px solid #e9eef6; background:linear-gradient(108deg,#fff 15%,#f2f7ff 73%,#e6f1ff 100%); border-radius:0 0 12px 12px; padding:1.15rem 1.2rem; display:flex; align-items:center; justify-content:space-between; min-height:145px; margin-bottom:1.1rem; overflow:hidden; }
      .va-hero-copy { border-left:6px solid var(--blue); padding-left:1.05rem; }
      .va-hero h1 { font-size:clamp(1.5rem,2.5vw,2.7rem); line-height:1.15; margin:0 0 .45rem; font-weight:800; }
      .va-hero p { margin:0; color:var(--muted); font-size:1rem; }
      .va-car { width:280px; max-width:30%; height:auto; flex-shrink:0; opacity:.95; }
      .st-key-search_panel, .st-key-map_panel, .st-key-recommend_panel { background:#fff; border:1px solid var(--line) !important; border-radius:16px; padding:0.95rem 1rem 1.3rem; overflow:visible; box-shadow:0 3px 14px rgba(30,58,100,.045); }
      .va-panel-title { font-size:1.22rem; font-weight:800; color:var(--navy); margin:0 0 .9rem; padding-bottom:.65rem; border-bottom:1px solid #eaf0f7; }
      .va-panel-title b { color:var(--blue); margin-right:.4rem; }
      .st-key-search_panel label, .st-key-search_panel .stMarkdown strong { color:var(--navy); font-weight:650; }
      div.stButton > button[kind="primary"] { background:var(--blue); color:#fff; border:0; border-radius:10px; min-height:3rem; font-weight:750; box-shadow:0 3px 12px rgba(18,101,232,.16); }
      div.stButton > button[kind="primary"]:hover { background:#0956cc; color:#fff; }
      .va-context { font-size:.76rem; color:var(--muted); padding:0.2rem 0; }
      .va-meta { color:var(--muted); font-size:.83rem; margin:0 0 .85rem; }
      .va-result { border:1px solid #dce6f2; border-radius:12px; padding:.8rem .85rem .72rem; margin-bottom:.75rem; background:#fff; }
      .va-result.selected { border:2px solid var(--blue); background:#eaf3ff; box-shadow:0 0 0 3px rgba(18,101,232,.08); }
      .va-selected-label { color:var(--blue);font-weight:750;font-size:.72rem;margin-top:.5rem; }
      .st-key-recommend_panel div.stButton button[kind="secondary"] { width:100%; min-height:1.8rem; padding:.27rem .7rem; border:1px solid #d7e7fb; background:#f5f9ff; color:#1a5bb5; font-size:.79rem; border-radius:8px; }
      .st-key-recommend_panel div.stButton button[kind="secondary"]:hover { border-color:var(--blue); background:#edf5ff; color:var(--blue); }
      .va-result.featured { background:linear-gradient(130deg,#f1f7ff,#fff); border-color:#bdd5fb; }
      .va-result-top { display:flex; align-items:center; gap:.7rem; }
      .va-rank { background:#e6f1ff; color:var(--blue); font-weight:850; min-width:40px; height:40px; border-radius:9px; display:flex; align-items:center; justify-content:center; font-size:1.02rem; }
      .va-station { font-size:1.02rem; font-weight:770; color:var(--navy); }
      .va-dist { font-size:.79rem; color:var(--muted); padding-top:.12rem; }
      .va-prob { margin-left:auto; text-align:right; color:var(--mint); font-size:1.25rem; font-weight:850; white-space:nowrap; }
      .va-prob small { display:block; color:var(--muted); font-size:.68rem; font-weight:500; }
      .va-progress { height:6px; border-radius:5px; background:#e5ecf4; overflow:hidden; margin-top:.85rem; }
      .va-progress div { height:100%; background:#0ca58d; border-radius:5px; }
      .va-warning { border:1px solid #f4e6d6; background:#fff7ed; color:#805122; border-radius:10px; padding:.7rem .8rem; font-size:.78rem; margin-top:.65rem; }
      .va-map-legend { color:var(--muted); font-size:.75rem; margin-top:.25rem; }
      .va-footer { text-align:center; color:var(--muted); font-size:.75rem; padding:1.2rem 0 .4rem; }
      @media(max-width:1100px) { .va-car {display:none;} .va-hero {min-height:110px;} }
    </style>
    """, unsafe_allow_html=True)


@st.cache_data
def _stations() -> pd.DataFrame:
    return load_stations()


@st.cache_resource
def _backend() -> Backend:
    return get_backend()


def _init_state() -> None:
    if "lat" not in st.session_state or "lon" not in st.session_state:
        lat, lon = station_area_center(_stations())
        st.session_state["lat"] = round(lat, 6)
        st.session_state["lon"] = round(lon, 6)
    if "preset" not in st.session_state:
        st.session_state["preset"] = CENTER


def _apply_preset() -> None:
    if st.session_state["preset"] == CENTER:
        lat, lon = station_area_center(_stations())
        st.session_state["lat"] = round(lat, 6)
        st.session_state["lon"] = round(lon, 6)


def render_header(backend: Backend) -> None:
    """Brand header with embedded SVG (kept on one line to avoid Markdown code blocks)."""
    mode = "Real backend" if backend.label != "MOCK" else "Mock backend"
    logo = (
        '<svg class="va-logo-icon" viewBox="0 0 24 24" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<path d="M13.2 1.5L5.8 12.2h5.1l-1.1 10.3L18.2 9.8h-5l0-8.3z" '
        'fill="#1265E8"/></svg>'
    )
    car = (
        '<svg class="va-car" viewBox="0 0 340 155" '
        'xmlns="http://www.w3.org/2000/svg" fill="none" aria-hidden="true">'
        '<ellipse cx="158" cy="133" rx="138" ry="8" fill="#D9E9FB" opacity=".65"/>'
        '<path d="M31 101 L39 79 Q43 71 57 69 L87 64 L117 34 '
        'Q124 27 137 27 H204 Q216 27 227 39 L252 66 L275 72 '
        'Q289 75 291 87 V108 Q291 116 282 116 H39 Q27 116 27 106 Z" '
        'fill="#E7F2FF" stroke="#568EDB" stroke-width="3" stroke-linejoin="round"/>'
        '<path d="M103 64 L128 38 Q132 35 140 35 H168 V64 Z" '
        'fill="#C9E1FB" stroke="#76A6E8" stroke-width="2"/>'
        '<path d="M177 35 H202 Q211 35 218 43 L237 64 H177 Z" '
        'fill="#C9E1FB" stroke="#76A6E8" stroke-width="2"/>'
        '<path d="M173 67 V110 M185 76 H199 M113 76 H127" '
        'stroke="#76A6E8" stroke-width="2.5" stroke-linecap="round"/>'
        '<circle cx="92" cy="114" r="22" fill="#FFFFFF" '
        'stroke="#568EDB" stroke-width="4"/>'
        '<circle cx="92" cy="114" r="10" fill="#D7E9FF" '
        'stroke="#91B7EE" stroke-width="2"/>'
        '<circle cx="239" cy="114" r="22" fill="#FFFFFF" '
        'stroke="#568EDB" stroke-width="4"/>'
        '<circle cx="239" cy="114" r="10" fill="#D7E9FF" '
        'stroke="#91B7EE" stroke-width="2"/>'
        '<circle cx="158" cy="87" r="13" fill="#FFFFFF" '
        'stroke="#76A6E8" stroke-width="2"/>'
        '<path d="M160 77 L153 87 H159 L156 96 L165 84 H159 Z" '
        'fill="#1769E8"/>'
        '<rect x="296" y="24" width="32" height="103" rx="7" '
        'fill="#E3F0FF" stroke="#6099E8" stroke-width="3"/>'
        '<rect x="302" y="35" width="20" height="25" rx="4" '
        'fill="#FFFFFF" stroke="#91B7EE" stroke-width="2"/>'
        '<path d="M314 39 L308 49 H314 L311 56 L320 44 H314 L317 39" '
        'fill="#1769E8"/>'
        '<path d="M296 78 C278 78 288 115 264 113" '
        'stroke="#6099E8" stroke-width="3" stroke-linecap="round"/>'
        '</svg>'
    )
    header = (
        '<div class="va-header">'
        '<div class="va-logo-wrap">'
        f'{logo}<div class="va-logo-text">VoltAhead</div>'
        '</div>'
        f'<div class="va-status">◉ Historical replay · {html.escape(mode)}</div>'
        '</div>'
        '<div class="va-hero">'
        '<div class="va-hero-copy">'
        '<h1>Find your next charging station</h1>'
        '<p>AI-powered predictions for when you arrive.</p>'
        '</div>'
        f'{car}'
        '</div>'
    )
    st.markdown(header, unsafe_allow_html=True)


def search_panel(backend: Backend) -> tuple[dict | None, bool]:
    st.markdown('<div class="va-panel-title"><b>☷</b> Search Settings</div>', unsafe_allow_html=True)
    st.selectbox("Location", [CENTER, CUSTOM], key="preset", on_change=_apply_preset)
    if st.session_state["preset"] == CUSTOM:
        st.number_input("Latitude", min_value=-90.0, max_value=90.0, key="lat", format="%.6f", step=0.001)
        st.number_input("Longitude", min_value=-180.0, max_value=180.0, key="lon", format="%.6f", step=0.001)
    st.markdown(f'<div class="va-context">Lat: {st.session_state["lat"]:.4f} &nbsp;·&nbsp; Lon: {st.session_state["lon"]:.4f}</div>', unsafe_allow_html=True)
    radius = st.slider("Search radius (km)", 0.2, 10.0, 5.0, 0.1)
    st.markdown("**Arrival in**")
    horizon = st.radio("Prediction horizon", VALID_HORIZONS, index=0, horizontal=True,
                       format_func=lambda value: f"{value} min", label_visibility="collapsed")

    start, end = backend.replay_window()
    with st.expander("Demo Settings", expanded=False):
        st.caption("Historical simulation — choose a recorded moment.")
        default_date = min(start.date() + timedelta(days=44), end.date())
        selected_date = st.date_input("Historical date", value=default_date,
                                      min_value=start.date(), max_value=end.date())
        selected_time = st.time_input("Historical time", value=time(16, 30), step=300)
        st.caption(f"Recorded period: {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M}")

    run = st.button("Find stations", type="primary", width="stretch")
    when = datetime.combine(selected_date, selected_time)
    try:
        request = build_request(st.session_state["lat"], st.session_state["lon"], radius, when, int(horizon))
        if not start <= when <= end:
            raise ContractError("Choose a moment within the available historical replay period.")
    except ContractError as exc:
        st.error(str(exc))
        return None, False
    return request, run


def results_table(recs: list[Recommendation], horizon: int) -> pd.DataFrame:
    return pd.DataFrame([{
        "Rank": r.rank,
        "Station": r.station_id,
        "Distance (km)": r.distance_km,
        f"P(available in {horizon} min)": r.availability_probability,
        "Predicted": "Available" if r.predicted_availability == 1 else "Unavailable",
    } for r in recs])


def _select_station(station_id: str) -> None:
    """Persist the station selected via a recommendation card."""
    st.session_state["selected_station_id"] = str(station_id)


def render_map(request: dict, recs: list[Recommendation]) -> None:
    """Interactive PyDeck map; point selections highlight the matching card."""
    lat = request["user_latitude"]
    lon = request["user_longitude"]
    radius = request["radius_km"]
    centre = pd.DataFrame([{"latitude": lat, "longitude": lon,
                            "name": "Search center", "detail": "Selected search location"}])
    layers = [
        pdk.Layer("ScatterplotLayer", centre, id="search-radius", get_position="[longitude,latitude]",
                  get_radius=radius * 1000, get_fill_color=[20, 100, 232, 22],
                  get_line_color=[20, 100, 232, 165], stroked=True,
                  line_width_min_pixels=2, pickable=False),
        pdk.Layer("ScatterplotLayer", centre, id="search-center", get_position="[longitude,latitude]",
                  get_radius=42, get_fill_color=[20, 100, 232, 255],
                  radius_min_pixels=7, pickable=False),
    ]
    if recs:
        selected = st.session_state.get("selected_station_id")
        pts = pd.DataFrame([{
            "latitude": r.latitude, "longitude": r.longitude,
            "station_id": str(r.station_id),
            "name": f"Station {r.station_id}",
            "detail": f"Rank #{r.rank} · {r.distance_km:.2f} km · P(available): {r.availability_probability:.2%}",
            "label": f"{r.rank:02d}",
            "color": [12, 158, 133, 245] if str(r.station_id) == selected else [18, 101, 232, 235],
            "radius": 80 if str(r.station_id) == selected else 53,
        } for r in recs[:3]])
        layers.extend([
            pdk.Layer("ScatterplotLayer", pts, id="station-points",
                      get_position="[longitude,latitude]", get_radius="radius",
                      radius_min_pixels=20, radius_max_pixels=29, get_fill_color="color",
                      get_line_color=[255, 255, 255, 255], stroked=True,
                      line_width_min_pixels=2, pickable=True, auto_highlight=True),
            pdk.Layer("TextLayer", pts, id="station-labels",
                      get_position="[longitude,latitude]", get_text="label",
                      get_size=14, get_color=[255,255,255,255],
                      get_text_anchor="'middle'", get_alignment_baseline="'center'",
                      pickable=False),
        ])
    zoom = 14 if radius <= .6 else 13 if radius <= 1.2 else 12 if radius <= 2.5 else 11 if radius <= 5 else 10
    deck = pdk.Deck(layers=layers,
                    initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom),
                    tooltip={"html": "<b>{name}</b><br/>{detail}"},
                    map_style="light", height=515)
    event = st.pydeck_chart(deck, width="stretch", key="voltahead_station_map",
                            on_select="rerun", selection_mode="single-object")
    objects = event.selection.get("objects", {}).get("station-points", [])
    if objects:
        station_id = str(objects[0]["station_id"])
        # Only react to a *new* map selection. Existing selection must not
        # override later clicks on a card during Streamlit reruns.
        if st.session_state.get("last_map_selected_id") != station_id:
            st.session_state["last_map_selected_id"] = station_id
            st.session_state["selected_station_id"] = station_id
    st.markdown('<div class="va-map-legend">Search area &nbsp;·&nbsp; Click a numbered pin to highlight its recommendation</div>',
                unsafe_allow_html=True)


def render_recommendations(recs: list[Recommendation], horizon: int) -> None:
    st.markdown(f'<div class="va-meta">{len(recs)} stations found · {horizon}-minute prediction</div>',
                unsafe_allow_html=True)
    selected = st.session_state.get("selected_station_id")
    for i, r in enumerate(recs[:3]):
        station_id = str(r.station_id)
        station = html.escape(station_id)
        probability = max(0.0, min(100.0, 100 * r.availability_probability))
        classes = ["va-result"]
        if i == 0:
            classes.append("featured")
        if selected == station_id:
            classes.append("selected")
        cls = " ".join(classes)
        st.markdown(f"""
        <div class="{cls}">
          <div class="va-result-top">
            <div class="va-rank">{r.rank:02d}</div>
            <div><div class="va-station">Station {station}</div><div class="va-dist">📍 {r.distance_km:.2f} km away</div></div>
            <div class="va-prob">{r.availability_probability:.2%}<small>Predicted availability</small></div>
          </div>
          <div class="va-progress"><div style="width:{probability:.4f}%"></div></div>
          {'<div class="va-selected-label">✓ Selected on map</div>' if selected == station_id else ''}
        </div>""", unsafe_allow_html=True)
        st.button("✓ Selected" if selected == station_id else f"View station {station} on map",
                  key=f"select_station_{station_id}", on_click=_select_station,
                  args=(station_id,), width="stretch", type="secondary")
    if len(recs) > 3:
        with st.expander(f"View all {len(recs)} stations"):
            st.dataframe(results_table(recs, horizon), hide_index=True, width="stretch")


def main() -> None:
    apply_style()
    _init_state()
    try:
        backend = _backend()
    except BackendUnavailable as exc:
        st.error(f"Backend not available: {exc}")
        st.stop()

    render_header(backend)
    if backend.label == "MOCK":
        st.warning("MOCK MODE: availability probabilities are placeholders, not real model predictions.")

    search_col, map_col, results_col = st.columns([1.04, 1.62, 1.26], gap="medium")
    with search_col:
        with st.container(border=True, key="search_panel"):
            request, run = search_panel(backend)

    if run and request is not None:
        try:
            recs = backend.recommend(request)
            st.session_state["result"] = (request, recs)
            st.session_state["selected_station_id"] = str(recs[0].station_id) if recs else None
            st.session_state["last_map_selected_id"] = None
            st.session_state.pop("error", None)
        except (ContractError, Exception) as exc:
            st.session_state.pop("result", None)
            st.session_state["error"] = f"Recommendation failed: {exc}"

    saved = st.session_state.get("result")
    # Avoid showing old predictions for newly selected preferences.
    if saved is not None and request is not None and saved[0] == request:
        active_request, recs = saved
        show_results = True
    else:
        active_request, recs = request, []
        show_results = False

    with map_col:
        with st.container(border=True, key="map_panel"):
            if active_request is not None:
                render_map(active_request, recs)
            else:
                st.info("Choose a valid search location to view the map.")

    with results_col:
        with st.container(border=True, key="recommend_panel"):
            st.markdown('<div class="va-panel-title"><b>▥</b> Recommended Stations</div>', unsafe_allow_html=True)
            if "error" in st.session_state:
                st.error(st.session_state["error"])
            elif not show_results:
                st.info("Select your preferences and click **Find stations** to see recommendations.")
            elif not recs:
                st.warning("No recommendations for this location and historical moment. Try a larger radius or another location.")
            else:
                render_recommendations(recs, active_request["prediction_horizon"])
            st.markdown('<div class="va-warning">ⓘ &nbsp; Historical simulation — not live charging data.</div>',
                        unsafe_allow_html=True)

    if show_results:
        ts = datetime.fromisoformat(active_request["prediction_timestamp"])
        st.markdown(f'<div class="va-footer">Historical replay: {ts:%Y-%m-%d %H:%M} → '
                    f'{target_time(active_request):%Y-%m-%d %H:%M} · Not live availability</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="va-footer">VoltAhead · AI-powered EV charging recommendations · Offline historical replay prototype</div>',
                    unsafe_allow_html=True)


if __name__ == "__main__":
    main()

"""
RoadRisk AI - road accident risk for Noida / Greater Noida  (Streamlit prototype)

Run:  streamlit run app.py
Needs in the same folder:
    out/segments.csv            (from build_dataset.py)
    roads_noida_gn.csv          (from fetch_noida_roads.py; has the road shapes)
    model/final_model.joblib    (from train_model.py)
    reports/metrics.json        (optional, shown in the sidebar)
Install: pip install streamlit streamlit-folium folium shapely altair pandas numpy scikit-learn joblib
"""
import json
from pathlib import Path

import altair as alt
import folium
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from shapely import wkt
from shapely.geometry import LineString, Point
from streamlit_folium import st_folium

SEGMENTS_CSV = Path("out/segments.csv")
ROADS_CSV = Path("roads_noida_gn.csv")
MODEL_PATH = Path("model/final_model.joblib")
METRICS_JSON = Path("reports/metrics.json")

ORDER = ["Low", "Medium", "High"]
COLORS = {"Low": "#639922", "Medium": "#EF9F27", "High": "#E24B4A"}
FOG_LABELS = {0: "None", 1: "Light", 2: "Moderate", 3: "Dense"}
PRESETS = {  # choosing a weather type moves the other inputs to values that go together
    "Sunny": dict(vis=10.0, precip=0.0, fog=0, surf="Dry"),
    "Rainy": dict(vis=4.0, precip=5.0, fog=0, surf="Wet"),
    "Foggy": dict(vis=0.5, precip=0.0, fog=3, surf="Dry"),
}
COS_LAT = np.cos(np.radians(28.5))   # to compare distances in lat/lon without projecting

st.set_page_config(page_title="RoadRisk AI", page_icon="🛣️", layout="wide")


# ----------------------------------------------------------------------------- data
def stop_missing():
    missing = [str(p) for p in (SEGMENTS_CSV, ROADS_CSV, MODEL_PATH) if not p.exists()]
    if missing:
        st.error("Missing files: " + ", ".join(missing) + ". Run fetch_noida_roads.py, build_dataset.py and "
                 "train_model.py first, and start the app from the folder that contains them.")
        st.stop()


@st.cache_data
def load_segments():
    seg = pd.read_csv(SEGMENTS_CSV)
    geo = pd.read_csv(ROADS_CSV, usecols=["segment_id", "geometry_wkt"]).drop_duplicates("segment_id")
    seg = seg.merge(geo, on="segment_id", how="left")
    seg["name"] = seg["road_name"].fillna(seg["road_type"] + " road")
    coords = []
    for r in seg.itertuples():
        try:
            line = [(y, x) for x, y in wkt.loads(r.geometry_wkt).coords]      # (lat, lon) for folium
        except Exception:
            line = [(r.lat - 0.001, r.lon - 0.001), (r.lat + 0.001, r.lon + 0.001)]   # tiny stub if no shape
        coords.append(line)
    seg["coords"] = coords
    return seg


@st.cache_resource
def load_lines(_seg):
    return [LineString([(lon * COS_LAT, lat) for lat, lon in c]) for c in _seg["coords"]]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def snap(lat, lon, lines, max_deg=0.008):
    """Index of the road closest to a tapped point, or None if nothing is near."""
    pt = Point(lon * COS_LAT, lat)
    d = np.array([ln.distance(pt) for ln in lines])
    i = int(d.argmin())
    return i if d[i] <= max_deg else None


# ----------------------------------------------------------------------------- model helpers
def predict_proba(bundle, X):
    model = bundle["model"]
    raw = model.predict_proba(X[bundle["features"]])
    cls = list(model.classes_)
    return raw[:, [cls.index(c) for c in ORDER]]          # Low, Medium, High


def make_consistent(vis, precip, fog, surf):
    """Keep weather inputs physically consistent (the model never saw 'dense fog with 10 km visibility')."""
    notes = []
    if precip > 0.5 and surf != "Wet":
        surf = "Wet"; notes.append("Road surface set to Wet because it is raining.")
    if fog >= 2 and vis > 2.0:
        vis = 2.0; notes.append("Visibility limited to 2 km because fog is moderate or dense.")
    return vis, surf, notes


def build_row(road, req):
    return dict(
        lanes=road.lanes, speed_limit_kph=road.speed_limit_kph, length_m=road.length_m,
        construction_flag=int(req["construction"]), n_schools_300m=road.n_schools_300m,
        n_hospitals_300m=road.n_hospitals_300m, n_markets_300m=road.n_markets_300m, lat=road.lat, lon=road.lon,
        hour=req["hour"], visibility_km=req["vis"], precipitation_mm_h=req["precip"], fog_level=req["fog"],
        hist_crashes_per_year=road.hist_crashes_per_year, hist_risk_pct=road.hist_risk_pct,
        area=road.area, road_type=road.road_type, surface_type=road.surface_type, day_type=req["day_type"],
        weather=req["weather"], surface_state=req["surf"])


def explain(bundle, row, seg, ph_hours):
    """How much each group of inputs moves P(High) compared with a neutral setting (percentage points)."""
    neutral_road = dict(road_type=seg["road_type"].mode()[0], speed_limit_kph=float(seg["speed_limit_kph"].median()),
                        lanes=float(seg["lanes"].median()), surface_type="Asphalt", length_m=float(seg["length_m"].median()))
    groups = {
        "Weather & visibility": dict(weather="Sunny", visibility_km=10.0, precipitation_mm_h=0.0, fog_level=0, surface_state="Dry"),
        "Accident history": dict(hist_crashes_per_year=float(seg["hist_crashes_per_year"].median()), hist_risk_pct=50.0),
        "Schools, hospitals, markets nearby": dict(n_schools_300m=0, n_hospitals_300m=0, n_markets_300m=0),
        "Construction": dict(construction_flag=0),
        "Road type, speed limit, lanes": neutral_road,
    }
    variants = [row] + [{**row, **v} for v in groups.values()] + [{**row, "day_type": d} for d in ("Weekday", "Weekend")]
    ph = predict_proba(bundle, pd.DataFrame(variants))[:, 2]
    base = ph[0]
    eff = {name: (base - ph[i + 1]) * 100 for i, name in enumerate(groups)}
    eff["Weekday / weekend"] = (base - ph[-2:].mean()) * 100
    eff["Time of day"] = (base - np.mean(ph_hours)) * 100
    return pd.Series(eff)


# ----------------------------------------------------------------------------- map helpers
def risk_color(pct):
    return COLORS["High"] if pct >= 67 else COLORS["Medium"] if pct >= 34 else COLORS["Low"]


def road_map(seg, center, zoom):
    m = folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap", control_scale=True)
    for r in seg.itertuples():
        folium.PolyLine(r.coords, color=risk_color(r.hist_risk_pct), weight=4, opacity=0.85,
                        tooltip=f"{r.name} ({r.road_type})").add_to(m)
    return m


def highlight(road):
    fg = folium.FeatureGroup(name="selected")
    if road is not None:
        folium.PolyLine(road.coords, color="#1D4ED8", weight=9, opacity=0.9, tooltip="Selected road").add_to(fg)
    return fg


def show_map(m, fg, key, height, clicks=True):
    kw = dict(feature_group_to_add=fg, key=key, height=height,
              returned_objects=["last_clicked", "last_object_clicked"] if clicks else [])
    try:
        return st_folium(m, use_container_width=True, **kw)
    except TypeError:
        return st_folium(m, **kw)


def legend():
    st.markdown(
        f"<span style='color:{COLORS['High']}'>■</span> riskier than 67%+ of roads &nbsp; "
        f"<span style='color:{COLORS['Medium']}'>■</span> middle &nbsp; "
        f"<span style='color:{COLORS['Low']}'>■</span> safer history &nbsp; "
        f"<span style='color:#1D4ED8'>■</span> selected", unsafe_allow_html=True)


def prob_bars(p):
    html = ""
    for name, v in zip(ORDER, p):
        html += (f"<div style='display:flex;align-items:center;gap:10px;margin:6px 0'>"
                 f"<div style='width:70px'>{name}</div>"
                 f"<div style='flex:1;background:#8881;border-radius:6px;height:12px'>"
                 f"<div style='width:{v*100:.1f}%;background:{COLORS[name]};height:12px;border-radius:6px'></div></div>"
                 f"<div style='width:50px;text-align:right'>{v*100:.0f}%</div></div>")
    st.markdown(html, unsafe_allow_html=True)


# ----------------------------------------------------------------------------- state
def init_state():
    d = dict(page="input", weather="Sunny", hour=18, day_type="Weekday", sel=None, last_click=None, req=None)
    d.update(PRESETS["Sunny"])
    for k, v in d.items():
        st.session_state.setdefault(k, v)


def apply_preset():
    st.session_state.update(PRESETS[st.session_state.weather])


# ----------------------------------------------------------------------------- pages
def page_input(seg, lines):
    left, right = st.columns([1, 2], gap="large")

    with left:
        st.subheader("Trip conditions")
        st.radio("Weather", list(PRESETS), key="weather", horizontal=True, on_change=apply_preset)
        st.slider("Visibility (km)", 0.1, 10.0, step=0.1, key="vis", help="Right = clearer")
        st.slider("Precipitation (mm/h)", 0.0, 20.0, step=0.5, key="precip", help="Right = heavier rain")
        st.select_slider("Fog / haze", options=[0, 1, 2, 3], format_func=FOG_LABELS.get, key="fog")
        st.radio("Road surface", ["Dry", "Wet"], key="surf", horizontal=True)
        st.selectbox("Hour of day", list(range(24)), key="hour", format_func=lambda h: f"{h:02d}:00 - {h:02d}:59")
        st.radio("Day", ["Weekday", "Weekend"], key="day_type", horizontal=True)

    with right:
        st.subheader("Tap a road on the map")
        sel = st.session_state.sel
        idx = None if sel is None else int(seg.index[seg.segment_id == sel][0])
        road = None if idx is None else seg.iloc[idx]
        road_t = None if road is None else next(seg.iloc[[idx]].itertuples())
        center, zoom = ([road.lat, road.lon], 12) if road is not None else ([28.50, 77.43], 11)
        out = show_map(road_map(seg, center, zoom), highlight(road_t), "roadmap", 480)
        legend()

        click = (out or {}).get("last_object_clicked") or (out or {}).get("last_clicked")
        if click and (click["lat"], click["lng"]) != st.session_state.last_click:
            st.session_state.last_click = (click["lat"], click["lng"])
            hit = snap(click["lat"], click["lng"], lines)
            if hit is not None and seg.segment_id.iloc[hit] != st.session_state.sel:
                st.session_state.sel = seg.segment_id.iloc[hit]
                st.rerun()

        construction = False
        with st.container(border=True):
            if road is None:
                st.info("Tap any road to see its details here.")
            else:
                st.markdown(f"**{road['name']}** · {road['area']}")
                c1, c2, c3 = st.columns(3)
                c1.markdown(f"Road type  \n**{road['road_type']}**")
                c2.markdown(f"Surface  \n**{road['surface_type']}**")
                c3.markdown(f"Speed limit  \n**{road['speed_limit_kph']:.0f} km/h**")
                c1.markdown(f"Schools nearby  \n**{road['n_schools_300m']}**")
                c2.markdown(f"Hospitals nearby  \n**{road['n_hospitals_300m']}**")
                c3.markdown(f"Markets nearby  \n**{road['n_markets_300m']}**")
                st.markdown(f"History: riskier than **{road['hist_risk_pct']:.0f}%** of roads")
                st.progress(min(max(float(road["hist_risk_pct"]) / 100, 0.0), 1.0))
                construction = st.toggle("Ongoing construction", value=bool(road["construction_flag"]), key=f"cons_{sel}")

        _, btn = st.columns([3, 1])
        if btn.button("Predict risk →", type="primary", disabled=road is None, width="stretch", key="predict"):
            s = st.session_state
            vis, surf, notes = make_consistent(s.vis, s.precip, s.fog, s.surf)
            s.req = dict(weather=s.weather, vis=vis, precip=s.precip, fog=s.fog, surf=surf, hour=s.hour,
                         day_type=s.day_type, construction=construction, notes=notes)
            s.page = "results"
            st.rerun()


def page_results(seg, bundle):
    s = st.session_state
    road_t = next(seg[seg.segment_id == s.sel].itertuples())
    req = s.req
    if st.button("← Change inputs"):
        s.page = "input"; st.rerun()
    for n in req["notes"]:
        st.info(n)

    row = build_row(road_t, req)
    hours = pd.DataFrame([{**row, "hour": h} for h in range(24)])
    p_hours = predict_proba(bundle, hours)
    p = predict_proba(bundle, pd.DataFrame([row]))[0]
    label = ORDER[int(p.argmax())]
    effects = explain(bundle, row, seg, p_hours[:, 2])

    st.subheader(f"{road_t.name} · {road_t.area}")
    st.caption(f"{req['weather']} · visibility {req['vis']:.1f} km · rain {req['precip']:.1f} mm/h · fog {FOG_LABELS[req['fog']].lower()} · "
               f"{req['surf'].lower()} road · {req['hour']:02d}:00 · {req['day_type'].lower()}")

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(f"<div style='font-size:14px;opacity:.7'>Predicted risk</div>"
                    f"<div style='font-size:44px;font-weight:600;color:{COLORS[label]}'>{label}</div>"
                    f"<div style='opacity:.7'>{p.max()*100:.0f}% probability</div>", unsafe_allow_html=True)
        prob_bars(p)
        st.markdown("**Why this prediction**")
        st.caption("Change in High-risk probability caused by each factor, compared with a neutral setting "
                   "(clear, dry weather, typical road, average hour, median history). Red raises risk, green lowers it.")
        df = effects.sort_values(key=abs, ascending=False).reset_index()
        df.columns = ["factor", "points"]
        chart = alt.Chart(df).mark_bar().encode(
            x=alt.X("points:Q", title="percentage points of High-risk probability"),
            y=alt.Y("factor:N", sort=None, title=None),
            color=alt.condition(alt.datum.points > 0, alt.value(COLORS["High"]), alt.value(COLORS["Low"])),
            tooltip=["factor", alt.Tooltip("points:Q", format="+.1f")]).properties(height=240)
        st.altair_chart(chart, width="stretch")

    with right:
        st.markdown("**Risk over 24 hours on this road**")
        st.caption("Probability of High risk if today's conditions stayed the same all day.")
        curve = pd.DataFrame({"hour": range(24), "p_high": p_hours[:, 2] * 100})
        line = alt.Chart(curve).mark_line(color="#378ADD").encode(
            x=alt.X("hour:Q", title="hour of day", scale=alt.Scale(domain=[0, 23])),
            y=alt.Y("p_high:Q", title="P(High) %"))
        mark = alt.Chart(curve[curve.hour == req["hour"]]).mark_point(color=COLORS["High"], size=140, filled=True).encode(x="hour:Q", y="p_high:Q")
        st.altair_chart(line + mark, width="stretch")

        st.markdown("**Accident hotspot map**")
        show_map(road_map(seg, [road_t.lat, road_t.lon], 12), highlight(road_t), "hotmap", 330, clicks=False)
        legend()


# ----------------------------------------------------------------------------- main
def main():
    stop_missing()
    seg = load_segments()
    lines = load_lines(seg)
    bundle = load_model()
    init_state()

    st.title("🛣️ RoadRisk AI · Noida & Greater Noida")
    with st.sidebar:
        st.markdown("### About this prototype")
        st.warning("Trained on **simulated** crash data (real roads, simulated crashes). "
                   "Use it to demonstrate the method, not to judge real roads.")
        st.caption(f"Model: {bundle.get('best_name', 'n/a')}")
        if METRICS_JSON.exists():
            m = json.loads(METRICS_JSON.read_text())["test_calibrated"]
            st.caption(f"Held-out 2025 test: accuracy {m['accuracy']:.0%}, macro-F1 {m['macro_f1']:.2f}")

    if st.session_state.page == "results" and st.session_state.sel and st.session_state.req:
        page_results(seg, bundle)
    else:
        page_input(seg, lines)


main()

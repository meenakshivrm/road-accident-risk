#!/usr/bin/env python3
"""
build_dataset.py - SIMULATED road-accident-risk dataset for Noida / Greater Noida.

!! This is a simulation, not observed crash data. !!
No crash-level records with location exist publicly for Noida / Greater Noida, and the
reference file (Road.csv) has no dates or locations. So the crash counts are simulated on
top of real road segments. Every column is tagged [OSM] real road data, [REF] derived from
the reference file, [SIM] simulated/assumed, or [DERIVED]. Say so in your report.

Usage
  python build_dataset.py --reference Road.csv --roads roads_noida_gn.csv --out out/
  python build_dataset.py --reference Road.csv --demo --out out/     # stand-in roads (NOT real)

Design (why it looks like this)
  * One row = one road segment x year x hour x day-type x weather-state ("scenario").
  * Target risk_level (Low/Medium/High) comes from simulated crash counts over a fixed number
    of matched days per scenario, so rare weather is not mislabelled "safe" just because it is rare.
  * Time split: 2021-2024 = train (80%), 2025 = test (20%). 2020 is history only.
  * hist_* features for year Y only use years < Y, so there is no look-ahead leakage.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

CONFIG = dict(
    seed=42,
    history_years=[2020],            # simulated but not emitted as rows
    train_years=[2021, 2022, 2023, 2024],
    test_years=[2025],
    mean_crashes_per_scenario=12.0,  # NOISE SETTING of the simulation (chosen by the team for a ~87% accuracy ceiling; was 3.0 = ~79%). Disclose in the report.
    class_quantiles=(0.55, 0.85),    # Low <= q55 < Medium <= q85 < High (from TRAIN counts only)
    segment_random_effect_sd=0.5,    # unobserved road danger that only history can reveal
    # ---- ASSUMPTIONS ([SIM]); crash-only data cannot identify these, edit as you see fit ----
    class_factor={"motorway": 1.2, "trunk": 1.5, "primary": 1.3, "secondary": 1.0},
    surface_factor={"Asphalt": 1.0, "Concrete": 0.95, "Gravel": 1.5},
    poi_weights=dict(school=0.12, hospital=0.15, market=0.10),
    construction_rate=0.04, construction_factor=1.3,
    weather_coef=dict(precip=0.08, fog_level=0.18, low_vis=0.10),   # f = 1 + ...
    wet_surface_factor=1.15,
)
STATES = ["Sunny", "Rainy", "Foggy"]
DAYTYPES = ["Weekday", "Weekend"]
DEFAULT_SPEED = {"motorway": 100, "trunk": 80, "primary": 60, "secondary": 50}
DEFAULT_LANES = {"motorway": 4, "trunk": 4, "primary": 2, "secondary": 2}


# ----------------------------------------------------------------------------- reference
def load_reference(path):
    """Everything taken from Road.csv: hour profile, weekday/weekend profile, severity share."""
    df = pd.read_csv(path)
    hour = pd.to_datetime(df["Time"], format="%H:%M:%S", errors="coerce").dt.hour
    hc = hour.value_counts().reindex(range(24), fill_value=0) + 1          # +1 smoothing
    hour_factor = (hc / hc.mean()).to_dict()

    dow = df["Day_of_week"].value_counts()
    wk = dow[["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]].mean()
    we = dow[["Saturday", "Sunday"]].mean()
    day_factor = {"Weekday": wk / dow.mean(), "Weekend": we / dow.mean()}

    serious = df["Accident_severity"].isin(["Serious Injury", "Fatal injury"])
    p0, m = serious.mean(), 30.0                                            # shrink to overall
    wmap = {"Normal": "Sunny", "Raining": "Rainy", "Raining and Windy": "Rainy", "Fog or mist": "Foggy"}
    wg = df["Weather_conditions"].map(wmap)
    lg = np.where(df["Light_conditions"].eq("Daylight"), "Day", "Night")
    sev = {}
    for s in STATES:
        for l in ["Day", "Night"]:
            sel = (wg == s) & (lg == l)
            n, k = int(sel.sum()), int(serious[sel].sum())
            sev[(s, l)] = (k + m * p0) / (n + m)
    return dict(hour_factor=hour_factor, day_factor=day_factor, sev=sev, p_serious_overall=p0,
                n_reference_rows=len(df))


# ----------------------------------------------------------------------------- roads
def standin_roads(n, rng):
    """NOT real roads. Random points in rough Noida / Greater Noida boxes, for testing only."""
    area = rng.choice(["Noida", "Greater Noida"], n, p=[0.6, 0.4])
    lat = np.where(area == "Noida", rng.uniform(28.50, 28.62, n), rng.uniform(28.40, 28.50, n))
    lon = np.where(area == "Noida", rng.uniform(77.30, 77.45, n), rng.uniform(77.45, 77.60, n))
    hw = rng.choice(["motorway", "trunk", "primary", "secondary"], n, p=[0.1, 0.2, 0.3, 0.4])
    surf = rng.choice(["asphalt", "concrete", "gravel", None], n, p=[0.45, 0.1, 0.03, 0.42])
    return pd.DataFrame(dict(
        segment_id=[f"STANDIN-{i:04d}" for i in range(n)], road_name=[f"Stand-in road {i}" for i in range(n)],
        ref=None, highway=hw, lanes=rng.choice([2, 3, 4, 6, np.nan], n), maxspeed_kph=np.where(rng.random(n) < 0.3, np.nan, 0),
        surface=surf, length_m=rng.uniform(150, 2500, n).round(0), lat=lat.round(5), lon=lon.round(5), area=area,
        n_schools_300m=rng.poisson(0.4, n), n_hospitals_300m=rng.poisson(0.15, n), n_markets_300m=rng.poisson(0.3, n),
        geometry_wkt=None))


def map_surface(s):
    s = "" if pd.isna(s) else str(s).lower()
    if s.startswith("concrete"): return "Concrete", False
    if s in ("asphalt", "paved"): return "Asphalt", False
    if s in ("gravel", "unpaved", "compacted", "dirt", "ground", "fine_gravel", "sand"): return "Gravel", False
    return "Asphalt", True                                                   # missing -> asphalt, flagged


def road_type(r):
    name = f"{r.road_name} {r.ref}".lower()
    pois = r.n_schools_300m + r.n_hospitals_300m + r.n_markets_300m
    if "expressway" in name or r.highway == "motorway": return "Expressway"
    if r.highway == "trunk" or str(r.ref).upper().startswith(("NH", "SH")): return "Highway"
    if r.highway in ("primary", "secondary") and pois > 0: return "Urban"
    return "Rural"


def prepare_segments(roads, rng, max_segments, cfg):
    r = roads.copy()
    r["highway"] = r["highway"].astype(str).str.replace("_link", "", regex=False)
    r = r[r["highway"].isin(DEFAULT_SPEED) & (r["length_m"] >= 100)].drop_duplicates("segment_id")
    if len(r) > max_segments:
        r = r.sample(max_segments, random_state=cfg["seed"])
    r = r.reset_index(drop=True)
    r["lanes"] = pd.to_numeric(r["lanes"], errors="coerce")
    r["lanes_imputed"] = r["lanes"].isna()
    r["lanes"] = r["lanes"].fillna(r.groupby("highway")["lanes"].transform("median")).fillna(r["highway"].map(DEFAULT_LANES)).round()
    r["speed_limit_kph"] = r["maxspeed_kph"].where(r["maxspeed_kph"] > 0, np.nan)
    r["speed_imputed"] = r["speed_limit_kph"].isna()
    r["speed_limit_kph"] = r["speed_limit_kph"].fillna(r["highway"].map(DEFAULT_SPEED))
    m = r["surface"].apply(map_surface)
    r["surface_type"], r["surface_imputed"] = [x[0] for x in m], [x[1] for x in m]
    r["road_type"] = r.apply(road_type, axis=1)
    r["construction_flag"] = (rng.random(len(r)) < cfg["construction_rate"]).astype(int)   # [SIM]
    w = cfg["poi_weights"]
    poi_f = np.minimum(1 + w["school"] * r.n_schools_300m + w["hospital"] * r.n_hospitals_300m
                       + w["market"] * r.n_markets_300m, 2.5)
    base = (r["highway"].map(cfg["class_factor"]) * (r["length_m"].clip(lower=100) / 1000) ** 0.7
            * (r["speed_limit_kph"] / 60) ** 0.5 * poi_f * r["surface_type"].map(cfg["surface_factor"])
            * np.where(r["construction_flag"] == 1, cfg["construction_factor"], 1.0)
            * np.exp(rng.normal(0, cfg["segment_random_effect_sd"], len(r))))
    r["_base"] = base
    return r


# ----------------------------------------------------------------------------- weather
def draw_weather(state, rng):
    n = len(state)
    vis, precip, fog = np.zeros(n), np.zeros(n), np.zeros(n, dtype=int)
    surf = np.full(n, "Dry", dtype=object)
    s = np.where(state == "Sunny")[0]
    haze = rng.random(len(s)) < 0.10                                          # light haze on some clear days
    vis[s] = np.where(haze, rng.uniform(3.5, 6, len(s)), rng.uniform(6, 10, len(s)))
    fog[s] = haze.astype(int)
    r = np.where(state == "Rainy")[0]
    precip[r] = np.clip(rng.lognormal(np.log(3.5), 0.7, len(r)), 0.3, 20)
    vis[r] = np.clip(8 - 0.35 * precip[r] + rng.normal(0, 0.6, len(r)), 1.0, 7.5)
    fog[r] = (rng.random(len(r)) < 0.08).astype(int)
    surf[r] = np.where(rng.random(len(r)) < 0.92, "Wet", "Dry")
    f = np.where(state == "Foggy")[0]
    fog[f] = rng.choice([2, 3], len(f))
    vis[f] = np.where(fog[f] == 3, rng.uniform(0.1, 1.0, len(f)), rng.uniform(0.8, 2.5, len(f)))
    surf[f] = np.where(rng.random(len(f)) < 0.25, "Wet", "Dry")
    return vis.round(2), precip.round(2), fog, surf


# ----------------------------------------------------------------------------- build
def build(ref, seg, cfg, rng):
    years = cfg["history_years"] + cfg["train_years"] + cfg["test_years"]
    cells = pd.MultiIndex.from_product([range(24), DAYTYPES, STATES], names=["hour", "day_type", "weather"]).to_frame(index=False)
    idx = pd.MultiIndex.from_product([range(len(seg)), years, range(len(cells))], names=["s", "year", "c"]).to_frame(index=False)
    df = pd.concat([seg.loc[idx.s, ["segment_id", "area", "road_name", "road_type", "highway", "surface_type", "lanes",
                                    "speed_limit_kph", "length_m", "construction_flag", "n_schools_300m",
                                    "n_hospitals_300m", "n_markets_300m", "lat", "lon", "speed_imputed",
                                    "surface_imputed", "lanes_imputed", "_base"]].reset_index(drop=True),
                    idx[["year"]], cells.loc[idx.c].reset_index(drop=True)], axis=1)
    df["visibility_km"], df["precipitation_mm_h"], df["fog_level"], df["surface_state"] = draw_weather(df["weather"].to_numpy(), rng)

    wc = cfg["weather_coef"]
    f_weather = (1 + wc["precip"] * df.precipitation_mm_h + wc["fog_level"] * df.fog_level
                 + wc["low_vis"] * np.maximum(0, 5 - df.visibility_km)) * np.where(df.surface_state == "Wet", cfg["wet_surface_factor"], 1.0)
    mu = (df["_base"] * df["hour"].map(ref["hour_factor"]) * df["day_type"].map(ref["day_factor"]) * f_weather).to_numpy()
    mu = mu * cfg["mean_crashes_per_scenario"] / mu.mean()
    df["aux_crash_count"] = rng.poisson(mu)

    # leakage-free history: totals of earlier years only
    tot = df.groupby(["segment_id", "year"])["aux_crash_count"].sum().unstack("year")
    rows = []
    for y in years:
        prev = [p for p in years if p < y]
        per_year = tot[prev].sum(axis=1) / len(prev) if prev else pd.Series(np.nan, index=tot.index)
        rows.append(pd.DataFrame({"segment_id": tot.index, "year": y, "hist_crashes_per_year": per_year.values,
                                  "hist_years": len(prev), "hist_risk_pct": per_year.rank(pct=True).mul(100).round(0).values}))
    df = df.merge(pd.concat(rows), on=["segment_id", "year"], how="left")
    df = df[~df.year.isin(cfg["history_years"])].copy()

    light = np.where((df.hour >= 19) | (df.hour < 6), "Night", "Day")
    df["p_serious_fatal"] = [round(ref["sev"][(w, l)], 4) for w, l in zip(df.weather, light)]
    df["hist_crashes_per_year"] = df["hist_crashes_per_year"].round(1)

    train = df[df.year.isin(cfg["train_years"])].copy()
    t1, t2 = np.quantile(train["aux_crash_count"], cfg["class_quantiles"], method="higher")
    df["risk_level"] = np.select([df.aux_crash_count <= t1, df.aux_crash_count <= t2], ["Low", "Medium"], "High")
    df["data_source"] = "SIMULATED_from_reference"
    df = df.drop(columns="_base")
    return df, dict(threshold_low_max=int(t1), threshold_medium_max=int(t2))


def sanity_check(train, test):
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, f1_score
    except ImportError:
        return {"skipped": "scikit-learn not installed"}
    drop = ["segment_id", "road_name", "risk_level", "aux_crash_count", "data_source", "p_serious_fatal", "year"]
    X = pd.get_dummies(pd.concat([train, test]).drop(columns=drop), dtype=float)
    Xtr, Xte = X.iloc[:len(train)], X.iloc[len(train):]
    out = {"majority_baseline_acc": round(float((test.risk_level == train.risk_level.mode()[0]).mean()), 3)}
    for name, cols in [("with_history", Xtr.columns), ("without_history", [c for c in Xtr.columns if not c.startswith("hist_")])]:
        m = RandomForestClassifier(200, max_depth=14, n_jobs=-1, class_weight="balanced", random_state=0).fit(Xtr[cols], train.risk_level)
        p = m.predict(Xte[cols])
        out[name] = dict(acc=round(accuracy_score(test.risk_level, p), 3), macro_f1=round(f1_score(test.risk_level, p, average="macro"), 3))
    return out


DICT = """# Data dictionary (SIMULATED dataset, see build_report.json)

Tags: [OSM] real road data, [REF] derived from Road.csv, [SIM] simulated/assumed, [DERIVED] computed.

| Column | Meaning |
|---|---|
| segment_id, road_name, area, lat, lon | [OSM] road segment, Noida or Greater Noida, midpoint |
| road_type | [DERIVED] Expressway / Highway / Urban / Rural from OSM class, name and nearby places |
| surface_type | [OSM] Asphalt / Concrete / Gravel (missing tag -> Asphalt, see surface_imputed) |
| lanes, length_m | [OSM] lanes (missing -> median of that road class, see lanes_imputed), length |
| speed_limit_kph | [OSM] maxspeed, else class default (see speed_imputed) |
| speed_imputed, surface_imputed, lanes_imputed | True where the value was filled in rather than read from OSM |
| n_schools_300m, n_hospitals_300m, n_markets_300m | [OSM] places within 300 m of the segment |
| construction_flag | [SIM] 0/1, random per segment |
| year, hour (0-23), day_type | scenario keys (Weekday/Weekend) |
| weather (Sunny/Rainy/Foggy), visibility_km, precipitation_mm_h, fog_level (0-3), surface_state (Dry/Wet) | [SIM] drawn to be consistent with each other |
| hist_crashes_per_year | [SIM] segment's simulated crashes in EARLIER years only; a relative index, not a literal annual count |
| hist_years | number of earlier years used |
| hist_risk_pct | [DERIVED] percentile (0-100) of hist_crashes_per_year among all segments |
| p_serious_fatal | [REF] share of reference crashes that were serious/fatal for this weather and day/night (shrunk to the overall rate; reference has only 10 fog records) |
| risk_level | TARGET: Low / Medium / High, thresholds taken from TRAIN crash counts only |
| aux_crash_count | [SIM] counts behind risk_level over a fixed number of matched days. DO NOT use as a feature (leakage) |
| data_source | always SIMULATED_from_reference |

Where each ingredient comes from
* [REF] hour-of-day profile and weekday/weekend profile of crashes, serious/fatal share. The reference file looks like it
  is from a different country (it has snow and church areas), so these are borrowed patterns, not Noida facts.
* [SIM] all multipliers (road class, speed, nearby places, surface, weather, construction) are assumptions in CONFIG.
  Crash-only data cannot identify them, so models trained here learn these assumptions.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--roads")
    ap.add_argument("--demo", action="store_true", help="use stand-in roads (NOT real)")
    ap.add_argument("--max-segments", type=int, default=120)
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    cfg, rng = CONFIG, np.random.default_rng(CONFIG["seed"])
    if a.roads:
        roads, roads_source = pd.read_csv(a.roads), "OpenStreetMap via fetch_noida_roads.py"
    elif a.demo:
        roads, roads_source = standin_roads(max(a.max_segments * 2, 200), rng), "STAND-IN (NOT REAL ROADS)"
        roads["maxspeed_kph"] = roads["maxspeed_kph"].replace(0, 60).where(roads["maxspeed_kph"].notna())
    else:
        raise SystemExit("give --roads roads_noida_gn.csv (from fetch_noida_roads.py) or --demo")
    ref = load_reference(a.reference)
    seg = prepare_segments(roads, rng, a.max_segments, cfg)
    df, thr = build(ref, seg, cfg, rng)

    train, test = df[df.year.isin(cfg["train_years"])], df[df.year.isin(cfg["test_years"])]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False); test.to_csv(out / "test.csv", index=False)
    last = df.year.max()
    seg_out = df[df.year == last].drop_duplicates("segment_id")[["segment_id", "road_name", "area", "road_type", "surface_type",
              "speed_limit_kph", "lanes", "length_m", "construction_flag", "n_schools_300m", "n_hospitals_300m",
              "n_markets_300m", "lat", "lon", "hist_crashes_per_year", "hist_risk_pct"]]
    seg_out.to_csv(out / "segments.csv", index=False)
    (out / "data_dictionary.md").write_text(DICT)
    report = dict(roads_source=roads_source, n_segments=len(seg), rows_train=len(train), rows_test=len(test),
                  train_share=round(len(train) / len(df), 4), thresholds=thr,
                  class_share_train=train.risk_level.value_counts(normalize=True).round(3).to_dict(),
                  class_share_test=test.risk_level.value_counts(normalize=True).round(3).to_dict(),
                  reference_rows_used=ref["n_reference_rows"], sanity_check=sanity_check(train, test), config=cfg)
    (out / "build_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != "config"}, indent=2, default=str))


if __name__ == "__main__":
    main()

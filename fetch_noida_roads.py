#!/usr/bin/env python3
"""
fetch_noida_roads.py - download major roads of Noida + Greater Noida from OpenStreetMap
and write roads_noida_gn.csv for build_dataset.py.

Setup : pip install osmnx geopandas pandas numpy shapely
Run   : python fetch_noida_roads.py --out roads_noida_gn.csv
Needs internet (OpenStreetMap / Overpass). Takes a few minutes.

Check the result before using it (OSM tags are patchy):
  * the printed tag coverage for surface / maxspeed / lanes
  * plot lat/lon of the CSV and look at it against a map; if the Noida or Greater Noida
    boundary came back oddly shaped, replace the place names in PLACES.
"""
import argparse, re
import numpy as np
import pandas as pd
import geopandas as gpd
import osmnx as ox

# Several spellings are tried in order; if none returns a boundary polygon, a rough box is used instead.
PLACES = {
    "Noida": ["Noida, Uttar Pradesh, India", "Noida, Gautam Buddha Nagar, Uttar Pradesh, India"],
    "Greater Noida": ["Greater Noida, Uttar Pradesh, India", "Greater Noida, Gautam Buddha Nagar, Uttar Pradesh, India",
                      "Greater Noida, India", "Greater Noida"],
}
FALLBACK_BOX = {          # (west, south, east, north) in degrees; approximate, used only if OSM has no boundary polygon
    "Noida": (77.30, 28.48, 77.46, 28.64),
    "Greater Noida": (77.38, 28.34, 77.65, 28.62),
}
ROAD_FILTER = '["highway"~"motorway|motorway_link|trunk|trunk_link|primary|primary_link|secondary|secondary_link"]'
UTM = 32643                      # metres; zone 43N covers Noida / Greater Noida
POI_TAGS = {"amenity": ["school", "hospital", "marketplace"]}
POI_COLS = {"school": "n_schools_300m", "hospital": "n_hospitals_300m", "marketplace": "n_markets_300m"}


ox.settings.useful_tags_way = sorted(set(ox.settings.useful_tags_way) | {"surface"})   # osmnx drops 'surface' by default


def get_polygon(name):
    """Boundary polygon for a place, trying several queries, else a rough box (and says so)."""
    for q in PLACES[name]:
        try:
            poly = ox.geocode_to_gdf(q).geometry.iloc[0]
            km2 = gpd.GeoSeries([poly], crs=4326).to_crs(UTM).area.iloc[0] / 1e6
            print(f"  {name}: boundary found with '{q}' ({km2:.0f} km2)")
            if km2 < 30:
                print(f"  WARNING: {name} boundary is small; check it covers the whole area")
            return poly
        except Exception as ex:
            print(f"  {name}: '{q}' gave no polygon ({type(ex).__name__})")
    from shapely.geometry import box
    print(f"  {name}: using a ROUGH BOX {FALLBACK_BOX[name]} instead; it may include roads outside the city")
    return box(*FALLBACK_BOX[name])


def first(v):
    return v[0] if isinstance(v, (list, tuple)) else v


def parse_speed(v):
    v = first(v)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    m = re.search(r"\d+(\.\d+)?", str(v))
    if not m:
        return np.nan
    x = float(m.group())
    return round(x * 1.609) if "mph" in str(v).lower() else x


def parse_int(v):
    v = first(v)
    m = re.search(r"\d+", str(v)) if v is not None and not (isinstance(v, float) and np.isnan(v)) else None
    return float(m.group()) if m else np.nan


def process(G, area_polys, pois):
    """G: osmnx graph, area_polys: {name: shapely polygon (EPSG:4326)}, pois: GeoDataFrame of amenities."""
    G = ox.convert.to_undirected(G)                       # one row per road piece, not per direction
    e = ox.graph_to_gdfs(G, nodes=False).reset_index()
    for c in ["highway", "lanes", "maxspeed", "name", "ref", "surface"]:
        if c not in e:
            e[c] = np.nan
    e_utm = e.to_crs(UTM)
    mid = e_utm.geometry.interpolate(0.5, normalized=True).set_crs(UTM).to_crs(4326)   # midpoint, computed in metres
    area = pd.Series("Noida", index=e.index)
    for name, poly in sorted(area_polys.items(), key=lambda kv: kv[0] == "Noida"):   # Noida last: wins any overlap
        area[mid.within(poly)] = name

    cnt = pd.DataFrame(index=e.index)
    if len(pois):
        pois = pois.reset_index(drop=True)
        pts = gpd.GeoDataFrame({"amenity": pois["amenity"].values}, geometry=pois.to_crs(UTM).geometry.centroid, crs=UTM)
        buf = gpd.GeoDataFrame({"seg": e.index}, geometry=e_utm.geometry.buffer(300), crs=UTM)
        j = gpd.sjoin(pts, buf, predicate="within")
        cnt = j.groupby(["seg", "amenity"]).size().unstack(fill_value=0).reindex(e.index, fill_value=0)

    out = pd.DataFrame({
        "segment_id": e["u"].astype(str) + "-" + e["v"].astype(str) + "-" + e["key"].astype(str),
        "road_name": e["name"].map(first), "ref": e["ref"].map(first), "highway": e["highway"].map(first),
        "lanes": e["lanes"].map(parse_int), "maxspeed_kph": e["maxspeed"].map(parse_speed),
        "surface": e["surface"].map(first), "length_m": e_utm.geometry.length.round(0),
        "lat": mid.y.round(5), "lon": mid.x.round(5), "area": area, "geometry_wkt": e.geometry.to_wkt()})
    for amenity, col in POI_COLS.items():
        out[col] = cnt[amenity].values if amenity in cnt else 0
    return out[out["length_m"] >= 50].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="roads_noida_gn.csv")
    a = ap.parse_args()
    print("finding boundaries ...")
    polys = {n: get_polygon(n) for n in PLACES}
    from shapely.ops import unary_union
    union = unary_union(list(polys.values()))
    print("downloading roads ...")
    G = ox.graph_from_polygon(union, custom_filter=ROAD_FILTER, simplify=True, retain_all=True)
    print("downloading schools / hospitals / markets ...")
    try:
        pois = ox.features_from_polygon(union, tags=POI_TAGS)
    except Exception as ex:                                # no amenities found
        print("no amenities:", ex)
        pois = gpd.GeoDataFrame({"amenity": []}, geometry=[], crs=4326)
    roads = process(G, polys, pois)
    roads.to_csv(a.out, index=False)
    print(f"{len(roads)} segments -> {a.out}")
    print("share of segments with a tag (low = will be imputed):")
    for c in ["surface", "maxspeed_kph", "lanes", "road_name"]:
        print(f"  {c:13s} {roads[c].notna().mean():.0%}")
    print(roads.groupby(["area", "highway"]).size())


if __name__ == "__main__":
    main()

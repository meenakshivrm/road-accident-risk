# Data dictionary (SIMULATED dataset, see build_report.json)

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

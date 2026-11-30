# Road Accident Risk Prediction for Noida and Greater Noida
**A simulation-based machine-learning prototype with a map-based web app**

| | |
|---|---|
| Authors | `<your name(s)>` |
| Course | Data Analysis |
| University | `<your university>` |
| Teacher | `<teacher name>` |
| Date | `<submission date>` |

> **Read this first.** The roads in this project are real (OpenStreetMap). The **crashes are simulated**, because no public crash-level data (date, time, location) exists for Noida or Greater Noida. All accuracy figures below measure how well the model recovers the patterns built into the simulation. They are **not** evidence of how well it predicts real crashes.

---

## 1. Summary
We built a pipeline and a web app that predicts a **risk level (Low / Medium / High)** for a chosen road, hour, day type and weather in Noida and Greater Noida. The pipeline downloads the real major-road network, builds a labelled dataset by simulating crashes on those roads, trains and compares three models, and serves the best one through a Streamlit app where the user taps a road on a map.

Best model: **calibrated gradient boosting**. On the held-out 2025 test set (57,600 scenarios) it reached **87.7% accuracy, macro-F1 0.858 and ROC-AUC 0.968**, against 58.5% for always guessing the most common class ("Low").

## 2. Problem statement
> *To develop a machine learning-based system for predicting road accident risk using factors such as weather conditions, road conditions, traffic volume, time, and location.*

**Scope.** Noida and Greater Noida (the project first considered Delhi as well and was narrowed to these two). **Traffic volume** was not available as data, so road class, lane count, speed limit and nearby schools, hospitals and markets act as indirect proxies (see Limitations).

## 3. Why the crashes are simulated
We searched for crash-level records for Delhi-NCR. What is published is aggregate only: yearly crash, victim and vehicle-type tables (Delhi Traffic Police figures republished on OpenCity) and city-wise totals compiled from national road-accident reports. We found nothing with crash date, time and location for Noida or Greater Noida. A public Kaggle file called "Road Accident Severity in India" (12,316 rows) was used as the reference file, but it has no dates or locations and appears not to come from India (it contains snow and "church areas").

So we kept the **real roads** and **simulated the crashes**. Consequences:
- The model learns the rules we put into the simulation, including some of our own assumptions.
- High accuracy shows the pipeline works. It does not show the system can find dangerous real roads.
- With real crash records (for example from the traffic police) the same pipeline could be re-run unchanged.

## 4. Data sources
| Source | What we used | Real or simulated |
|---|---|---|
| OpenStreetMap | Road geometry, road class, speed limit, lanes, surface, schools, hospitals, markets | Real |
| `Road.csv` (Kaggle reference file) | Hour-of-day crash pattern, weekday/weekend pattern, share of serious or fatal crashes | Real, but from a different place |
| Simulation | Weather values, construction flag, crash counts, risk labels, accident history | Simulated |

## 5. Data collection (`fetch_noida_roads.py`)
- Library: **osmnx** with OpenStreetMap data.
- Roads kept: motorway, trunk, primary and secondary (with their `_link` ramps).
- Boundaries: Noida's boundary was found (about 211 km²). OpenStreetMap returned no boundary polygon for Greater Noida, so a **rough bounding box** (77.38–77.65 E, 28.34–28.62 N) was used. It may include a few roads outside the city.
- Nearby places: the number of schools, hospitals and markets within **300 m** of each road, measured in a metric projection (EPSG:32643).
- Result: **1,048 road segments** (605 in Noida, 443 in Greater Noida).

| Area | motorway | trunk | primary | secondary | links (all classes) |
|---|---|---|---|---|---|
| Noida | 43 | 25 | 60 | 307 | 170 |
| Greater Noida | 32 | 39 | 0 | 275 | 97 |

Share of segments that carried each tag in OpenStreetMap: surface **50%**, speed limit **12%**, lanes **39%**, road name **52%**.

## 6. Cleaning and feature engineering
| Problem | What we did |
|---|---|
| Speed limit missing on 88% of roads | Filled with a typical value for the road class (motorway 100, trunk 80, primary 60, secondary 50 km/h); flagged in `speed_imputed` |
| Surface missing on half the roads | Mapped OpenStreetMap values to Asphalt / Concrete / Gravel; missing became Asphalt; flagged in `surface_imputed` |
| Lanes missing on 61% of roads | Median of that road class, with defaults if needed; flagged in `lanes_imputed` |
| Messy tags (lists, "40 mph") | Parsed to numbers in km/h |
| Very short pieces and `_link` ramps | Segments under 100 m dropped; links merged into their parent class |
| Road type (expressway, highway, urban, rural) | Derived from OpenStreetMap class, road name or reference, and nearby places |
| Inconsistent weather inputs | Weather presets set visibility, rain, fog and surface together; the app also corrects impossible combinations (for example dense fog with 8 km visibility) |

**Model inputs (21):** lanes, speed limit, length, construction flag, schools / hospitals / markets nearby, latitude, longitude, hour, visibility, precipitation, fog level, accident history (`hist_crashes_per_year`, `hist_risk_pct`), area, road type, surface type, day type, weather, surface state (wet or dry).

**Deliberately excluded:** `aux_crash_count` (it is the label in disguise), segment ID and road name (just identifiers), the year, `p_serious_fatal` (depends only on weather and time of day) and `hist_years`.

## 7. Simulation design (`build_dataset.py`)
**Unit of analysis.** One row is one scenario: road segment × year × hour (24) × day type (2) × weather (Sunny, Rainy, Foggy). Each weather type has the same number of rows, because we are not simulating how often it rains, only what happens in each situation.

**Steps**
1. Select 400 random segments and fill missing values (Section 6).
2. Give each road a hidden danger level: road class factor × length^0.7 × (speed/60)^0.5 × nearby-places factor × surface factor × construction factor × a random road effect (log-normal, SD 0.5).
3. Create all scenarios for 2020–2025.
4. Draw weather values that go together: Sunny (visibility 6–10 km, or 3.5–6 km with light haze on 10% of rows), Rainy (rain 0.3–20 mm/h, lower visibility, wet road 92% of the time), Foggy (fog level 2 or 3, visibility 0.1–2.5 km).
5. Expected crashes = danger level × hour factor × day-type factor × weather factor. The hour and day-type factors come from `Road.csv`. The weather factor is `(1 + 0.08·rain + 0.18·fog level + 0.10·max(0, 5 − visibility)) × 1.15 if the road is wet`. The result is scaled so the average is 12 crashes per scenario.
6. Draw the actual crash count from a Poisson distribution around that expectation.
7. Accident history for a road in year Y is built from crashes in years **before** Y only, so nothing from the future leaks in.
8. Labels: using only the training years, the lowest 55% of counts are **Low**, the next 30% **Medium**, the top 15% **High**.
9. Split by time: 2021–2024 train, 2025 test. 2020 is used only for history.

**Assumptions we chose (not measured from data):** class factors (motorway 1.2, trunk 1.5, primary 1.3, secondary 1.0), surface factors (Asphalt 1.0, Concrete 0.95, Gravel 1.5), nearby-places weights (school 0.12, hospital 0.15, market 0.10, capped at 2.5), 4% of roads under construction with a 1.3 factor, and the weather formula above.

### The noise setting, and why it was changed
The Poisson step makes the labels random, so no model can be perfect. The size of that randomness is the setting `mean_crashes_per_scenario`.

| Setting | Best possible accuracy (approx.) |
|---|---|
| 3 (first run) | 79% |
| 6 | 83% |
| 12 (final) | 87% |
| 25 | 91% |

*(Estimated in a separate check using stand-in roads, because we know the simulated rates exactly.)*

The first run used **3**. A quick random-forest check scored **76.2%** accuracy and macro-F1 0.716, against a 66.4% majority baseline. The team then decided to aim for 80–90% accuracy and **raised the setting to 12 after seeing that first score**. The accuracy rose because the labels became less random, **not** because the model became better. This is reported openly so the 87.7% is not misread.

## 8. Dataset
- 400 roads × 144 scenarios per year; 2020 used for history, **2021–2024 train (230,400 rows)**, **2025 test (57,600 rows)**, an exact 80/20 split by time.
- Test class mix: Low 33,691 (58.5%), Medium 15,593 (27.1%), High 8,316 (14.4%).
- Every column is described in `data_dictionary.md`.

## 9. Modelling method (`train_model.py`)
- **Validation:** models were fitted on 2021–2023 and compared on 2024. The best model was chosen on 2024 only.
- **Models:** logistic regression, random forest, gradient boosting (scikit-learn), each inside a Pipeline with scaling for numeric columns and one-hot encoding for categorical ones.
- **Class balance:** rare classes were given more weight during training.
- **Calibration:** the chosen model was calibrated (isotonic) on 2024 so the Low / Medium / High percentages are trustworthy.
- **Final test:** 2025, used once.
- **Metrics:** accuracy, macro-F1, ROC-AUC (one-vs-rest), log-loss, confusion matrix, calibration curve, permutation importance.

## 10. Results (2025 test set)
| Model | Accuracy | Macro-F1 | ROC-AUC | Log-loss |
|---|---|---|---|---|
| Logistic regression | 72.7% | 0.695 | 0.880 | 0.624 |
| Random forest | 84.0% | 0.820 | 0.953 | 0.386 |
| Gradient boosting | 86.9% | 0.854 | 0.968 | 0.295 |
| **Gradient boosting, calibrated (final)** | **87.7%** | **0.858** | **0.968** | **0.292** |
| *Always predict "Low" (baseline)* | *58.5%* | | | |

Gradient boosting won on the validation year (macro-F1 0.854, against 0.820 for random forest and 0.698 for logistic regression).

**Per class (final model)**
| Class | Precision | Recall | F1 | Rows |
|---|---|---|---|---|
| Low | 0.932 | 0.920 | 0.926 | 33,691 |
| Medium | 0.773 | 0.771 | 0.772 | 15,593 |
| High | 0.853 | 0.899 | 0.876 | 8,316 |

**Reading the results**
- The model beats the 58.5% baseline by a wide margin and ranks risk well (ROC-AUC 0.968).
- It finds about 90% of High-risk scenarios (recall 0.899). Medium is the hardest class, as expected for a middle category.
- Calibration lowered log-loss from 0.295 to 0.292.
- At the chosen noise level the best possible accuracy is about 87%, so the model has learned almost everything that can be learned from this simulation.

**Figures** (created by `train_model.py` in `reports/`)

![Confusion matrix](reports/confusion_matrix.png)
![Model comparison](reports/model_comparison.png)
![Calibration of the High-risk probability](reports/calibration_high.png)
![Permutation importance](reports/feature_importance.png)

## 11. Web application (`app.py`)
Built with Streamlit, folium (maps) and altair (charts).
- **Input page:** a "Trip conditions" panel (weather, visibility, precipitation, fog level, road surface, hour, weekday/weekend) beside a map of the roads coloured by history (green, orange, red). Tapping a road selects the **nearest** road and shows its facts: type, surface, speed limit, schools / hospitals / markets nearby, "riskier than X% of roads", and a construction toggle.
- **Results page:** the predicted class with Low / Medium / High percentages; **why this prediction**; a **24-hour risk curve** for the chosen road; and a **hotspot map**.
- **Why this prediction** compares the High-risk probability with a neutral setting (clear dry weather, typical road, average hour, median history) one group of factors at a time. It is a what-if explanation, **not SHAP**.

**Testing carried out**
- A scripted run of the full flow (select road, change weather, predict) completed without errors.
- Tap-to-nearest-road returned the intended road in 40 of 40 trials, and a tap far from any road selected nothing.
- The model behaves in the expected direction: for one road, clear noon scored mostly Low and dense fog at 18:00 moved towards Medium.
- Manual browser testing by the team: `<describe what you tried and what you saw>`.

## 12. Limitations
- **Crashes are simulated.** The simulation multipliers are our assumptions, so the model largely learns them back.
- **87.7% is not a real-world accuracy.** It depends on the noise setting, which was changed after the first result (Section 7).
- **No traffic-volume data.** Road class, lanes, speed limit and nearby places are only proxies.
- **Weather is typed in by the user**, not read from a live feed.
- **Greater Noida's boundary is a rough box.**
- **OpenStreetMap tags are incomplete**: 88% of speed limits, half of the surfaces and 61% of the lane counts are filled in by rules.
- The construction flag is randomly assigned in the training data.
- The reference file comes from a different place and is used only for time patterns and the serious-crash share.
- This is a classroom prototype and must not be used for safety decisions.

## 13. Future work
- Train on real crash records (request them from the Delhi, Noida and Greater Noida traffic police).
- Add live weather by coordinates, and real traffic-volume data.
- Add SHAP explanations and a model-insights page.
- Export options for predictions and reports.
- Deploy the app online.

## 14. How to reproduce
```
pip install -r requirements.txt
python fetch_noida_roads.py --out roads_noida_gn.csv
python build_dataset.py --reference Road.csv --roads roads_noida_gn.csv --max-segments 400 --out out
python train_model.py --data out --models model --reports reports
python -m streamlit run app.py
```
The random seed is fixed (42), so the same inputs give the same dataset.

## 15. Attribution and references
- Road data: © OpenStreetMap contributors, available under the Open Database Licence (ODbL), <https://www.openstreetmap.org/copyright>.
- Reference file: Kaggle, "Road Accident Severity in India" (`Road.csv`, 12,316 rows).
- Delhi road crash statistics: Delhi Traffic Police, republished on OpenCity (<https://data.opencity.in>).
- Boeing, G. (2017). *OSMnx: New methods for acquiring, constructing, analyzing, and visualizing complex street networks.* Computers, Environment and Urban Systems.
- Pedregosa et al. (2011). *Scikit-learn: Machine learning in Python.* Journal of Machine Learning Research.
- Software: pandas, numpy, geopandas, shapely, folium, streamlit, streamlit-folium, altair, matplotlib, joblib.

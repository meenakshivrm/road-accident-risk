# Road Accident Risk Prediction: Noida and Greater Noida

A machine-learning prototype that predicts a **risk level (Low / Medium / High)** for a road, hour, day type and weather, with a map-based web app where you tap a road and press **Predict**.

> **Important:** the roads are real (OpenStreetMap) but the **crashes are simulated**, because no public crash-level data exists for Noida or Greater Noida. Accuracy figures show that the pipeline works. They are not real-world accuracy. See [REPORT.md](REPORT.md) for the full explanation.

## What it does
- Downloads the real major-road network of Noida and Greater Noida, plus nearby schools, hospitals and markets.
- Builds a labelled dataset by simulating crashes on those roads (time-based 80/20 split: train 2021–2024, test 2025).
- Trains and compares logistic regression, random forest and gradient boosting, and calibrates the best one.
- Serves a Streamlit app with a road map, trip-conditions panel, predicted risk with percentages, a "why this prediction" chart, a 24-hour risk curve and a hotspot map.

**Result (2025 test set):** calibrated gradient boosting reached 87.7% accuracy, macro-F1 0.858 and ROC-AUC 0.968, against 58.5% for always guessing "Low".

## Project structure
```
.
├── README.md              this file
├── REPORT.md              full project report
├── requirements.txt       Python packages
├── fetch_noida_roads.py   step 1: download roads from OpenStreetMap
├── build_dataset.py       step 2: build the simulated train/test data
├── train_model.py         step 3: compare models, calibrate, save the best
├── app.py                 step 4: the Streamlit web app
├── data_dictionary.md     what every dataset column means
├── reports/               figures and metrics produced by train_model.py
└── out/build_report.json  summary of the dataset build
```

## Quick start
Tested with Python 3.12 and 3.14. Step 1 needs an internet connection.

```bash
pip install -r requirements.txt

# 1. roads from OpenStreetMap -> roads_noida_gn.csv   (takes a few minutes)
python fetch_noida_roads.py --out roads_noida_gn.csv

# 2. build the simulated dataset -> out/train.csv, out/test.csv, out/segments.csv
python build_dataset.py --reference Road.csv --roads roads_noida_gn.csv --max-segments 400 --out out

# 3. train and evaluate -> model/final_model.joblib, reports/
python train_model.py --data out --models model --reports reports

# 4. start the app
python -m streamlit run app.py
```
Open <http://localhost:8501>. Always start the app with the command above, not by running `app.py` directly.

**No `Road.csv`?** It is the reference file (Kaggle "Road Accident Severity in India", 12,316 rows) and is not included in this repository. You can try the pipeline without real roads using `python build_dataset.py --reference Road.csv --demo --out demo_out`, which uses stand-in roads (not real).

## What is not in this repository (and why)
| Not included | Why | How to get it |
|---|---|---|
| `out/train.csv`, `out/test.csv`, `out/segments.csv` | Large, and derived from OpenStreetMap data | Step 2 recreates them (the random seed is fixed) |
| `roads_noida_gn.csv` | Derived from OpenStreetMap | Step 1 |
| `model/final_model.joblib` | Binary file tied to your scikit-learn version | Step 3 |
| `Road.csv` | Third-party file | Download from Kaggle |

## Limitations
- Crashes are simulated, and the simulation multipliers (effect of rain, fog, speed and so on) are our assumptions.
- No traffic-volume data; road class, lanes, speed limit and nearby places act as proxies.
- Weather is entered by the user, not read from a live feed.
- Greater Noida's boundary is a rough rectangle.
- Not for real safety decisions.

## Attribution
Road data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), under the Open Database Licence (ODbL). Built with osmnx, geopandas, scikit-learn, Streamlit, folium and altair.

## License
Code is released under the MIT License (see [LICENSE](LICENSE)). OpenStreetMap-derived data keeps its own ODbL terms.

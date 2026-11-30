#!/usr/bin/env python3
"""
train_model.py - compare models, calibrate the best one, evaluate once on the 2025 test set.

Usage:  python train_model.py --data out --models model --reports reports
Needs:  pip install scikit-learn pandas numpy matplotlib joblib

How it avoids cheating
  * Models are compared on 2024 (validation), after fitting on 2021-2023.
  * The best model is then calibrated on 2024 (so the Low/Medium/High percentages are trustworthy).
  * The 2025 test set is only used for the final report.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.frozen import FrozenEstimator
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, f1_score, log_loss, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, classification_report)
from sklearn.utils.class_weight import compute_sample_weight

NUMERIC = ["lanes", "speed_limit_kph", "length_m", "construction_flag", "n_schools_300m", "n_hospitals_300m",
           "n_markets_300m", "lat", "lon", "hour", "visibility_km", "precipitation_mm_h", "fog_level",
           "hist_crashes_per_year", "hist_risk_pct"]
CATEGORICAL = ["area", "road_type", "surface_type", "day_type", "weather", "surface_state"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "risk_level"
ORDER = ["Low", "Medium", "High"]
# NOT used as features: segment_id, road_name, year, aux_crash_count (leaks the answer), data_source,
# p_serious_fatal (depends only on weather/time), hist_years (just counts how many years exist)


def make_pipeline(clf):
    pre = ColumnTransformer([("num", StandardScaler(), NUMERIC),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    return Pipeline([("pre", pre), ("clf", clf)])


def candidates():
    return {
        "Logistic regression": LogisticRegression(max_iter=400),
        "Random forest": RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=5,
                                                n_jobs=-1, random_state=0),
        "Gradient boosting": HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_depth=8,
                                                            random_state=0),
    }


def metrics(model, X, y):
    raw = model.predict_proba(X)                                   # columns follow model.classes_ (alphabetical)
    cls = list(model.classes_)
    p = raw[:, [cls.index(c) for c in ORDER]]                      # re-ordered to Low, Medium, High
    pred = np.array(ORDER)[p.argmax(1)]
    yb = pd.get_dummies(pd.Categorical(y, categories=ORDER)).to_numpy()
    return dict(accuracy=round(accuracy_score(y, pred), 4),
                macro_f1=round(f1_score(y, pred, average="macro"), 4),
                f1_high=round(f1_score(y, pred, labels=["High"], average="macro"), 4),
                roc_auc_ovr=round(roc_auc_score(yb, p, average="macro"), 4),
                log_loss=round(log_loss(y, raw, labels=cls), 4)), pred, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="out")
    ap.add_argument("--models", default="model")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()
    Path(a.models).mkdir(exist_ok=True); Path(a.reports).mkdir(exist_ok=True)

    train = pd.read_csv(Path(a.data) / "train.csv"); test = pd.read_csv(Path(a.data) / "test.csv")
    last_train = train.year.max()
    fit_df, val_df = train[train.year < last_train], train[train.year == last_train]
    print(f"fit on {sorted(fit_df.year.unique())}, validate on {last_train}, test on {sorted(test.year.unique())}")

    # 1) compare models on validation year
    rows, fitted = [], {}
    for name, clf in candidates().items():
        print("training", name, "...")
        pipe = make_pipeline(clf)
        sw = compute_sample_weight("balanced", fit_df[TARGET])
        pipe.fit(fit_df[FEATURES], fit_df[TARGET], clf__sample_weight=sw)
        mv, _, _ = metrics(pipe, val_df[FEATURES], val_df[TARGET])
        mt, _, _ = metrics(pipe, test[FEATURES], test[TARGET])
        rows.append(dict(model=name, **{f"val_{k}": v for k, v in mv.items()}, **{f"test_{k}": v for k, v in mt.items()}))
        fitted[name] = pipe
    comp = pd.DataFrame(rows)
    best_name = comp.sort_values("val_macro_f1", ascending=False).iloc[0]["model"]   # chosen on VALIDATION only
    comp.to_csv(Path(a.reports) / "model_comparison.csv", index=False)
    print("\n", comp.to_string(index=False), f"\n\nbest on validation: {best_name}")

    # 2) calibrate best model on the validation year (probabilities -> trustworthy percentages)
    base = fitted[best_name]
    cal = CalibratedClassifierCV(FrozenEstimator(base), method="isotonic").fit(val_df[FEATURES], val_df[TARGET])
    m_raw, _, _ = metrics(base, test[FEATURES], test[TARGET])
    m_cal, pred, p = metrics(cal, test[FEATURES], test[TARGET])
    print("test, uncalibrated:", m_raw); print("test, calibrated  :", m_cal)
    print(classification_report(test[TARGET], pred, labels=ORDER, digits=3))

    # 3) figures for the report
    cm = confusion_matrix(test[TARGET], pred, labels=ORDER)
    ConfusionMatrixDisplay(cm, display_labels=ORDER).plot(cmap="Blues", values_format="d")
    plt.title(f"{best_name}: confusion matrix (2025 test)"); plt.tight_layout()
    plt.savefig(Path(a.reports) / "confusion_matrix.png", dpi=150); plt.close()

    ax = comp.set_index("model")[["test_accuracy", "test_macro_f1", "test_roc_auc_ovr"]].plot.bar(rot=0, figsize=(8, 4))
    ax.set_ylim(0, 1); ax.set_title("Model comparison on the 2025 test set"); plt.tight_layout()
    plt.savefig(Path(a.reports) / "model_comparison.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(5, 4))
    CalibrationDisplay.from_predictions((test[TARGET] == "High").astype(int), p[:, 2], n_bins=10, ax=ax, name="P(High)")
    ax.set_title("Calibration of the High-risk probability"); plt.tight_layout()
    plt.savefig(Path(a.reports) / "calibration_high.png", dpi=150); plt.close()

    samp = test.sample(min(15000, len(test)), random_state=0)
    imp = permutation_importance(cal, samp[FEATURES], samp[TARGET], scoring="f1_macro", n_repeats=3, random_state=0, n_jobs=1)
    imp_s = pd.Series(imp.importances_mean, index=FEATURES).sort_values()
    imp_s.plot.barh(figsize=(7, 5)); plt.title("Permutation importance (drop in macro-F1)"); plt.tight_layout()
    plt.savefig(Path(a.reports) / "feature_importance.png", dpi=150); plt.close()
    imp_s.sort_values(ascending=False).to_csv(Path(a.reports) / "feature_importance.csv", header=["importance"])

    # 4) save everything the app needs
    joblib.dump(dict(model=cal, features=FEATURES, numeric=NUMERIC, categorical=CATEGORICAL, order=ORDER,
                     best_name=best_name), Path(a.models) / "final_model.joblib")
    (Path(a.reports) / "metrics.json").write_text(json.dumps(dict(
        best_model=best_name, test_uncalibrated=m_raw, test_calibrated=m_cal,
        confusion_matrix=cm.tolist(), labels=ORDER, comparison=rows), indent=2))
    print("\nsaved:", Path(a.models) / "final_model.joblib", "and figures in", a.reports)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fit a compact Yeh mix→f_c predictor and export browser-ready JSON.

Protocol (matches datasets/uci_yeh/results.json primary seed 20261221):
  - Group-by-identical-input holdout (~20% groups)
  - Model selection only on train via GroupKFold
  - Export: standardized Ridge (alpha=1) + compact RandomForest

Does NOT touch frozen surrogate weights. Predicts scalar f_c only.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
XLS = ROOT / "datasets" / "uci_yeh" / "Concrete_Data.xls"
OUT_TS = ROOT / "virtual_utm" / "src" / "sim" / "yehMixPredictor.json"
OUT_DEMO = ROOT / "demo" / "yehMixPredictor.json"
SEED = 20261221
FEATURE_NAMES = [
    "cement",
    "slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_agg",
    "fine_agg",
    "age_days",
]


def mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > 1e-9
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def metrics(y_true, y_pred):
    return {
        "RMSE": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_pct": mape(y_true, y_pred),
    }


def load_xy():
    df = pd.read_excel(XLS)
    cols = list(df.columns)
    X = df.iloc[:, :8].to_numpy(dtype=float)
    y = df.iloc[:, 8].to_numpy(dtype=float)
    # Group by identical input vector (8 features including age)
    keys = pd.Series([tuple(np.round(row, 8)) for row in X])
    groups, _ = pd.factorize(keys, sort=False)
    return X, y, np.asarray(groups, dtype=int), cols


def main():
    X, y, groups, cols = load_xy()
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(gss.split(X, y, groups))
    Xtr, Xte = X[train_idx], X[test_idx]
    ytr, yte = y[train_idx], y[test_idx]
    gtr = groups[train_idx]

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)

    # Ridge alpha selection on train GroupKFold
    best_alpha, best_cv = 1.0, 1e18
    for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
        cv = GroupKFold(n_splits=5)
        rmses = []
        for a, b in cv.split(Xtr_s, ytr, gtr):
            m = Ridge(alpha=alpha)
            m.fit(Xtr_s[a], ytr[a])
            pred = m.predict(Xtr_s[b])
            rmses.append(math.sqrt(mean_squared_error(ytr[b], pred)))
        mean_rmse = float(np.mean(rmses))
        if mean_rmse < best_cv:
            best_cv, best_alpha = mean_rmse, alpha

    ridge = Ridge(alpha=best_alpha)
    ridge.fit(Xtr_s, ytr)
    ridge_test = metrics(yte, ridge.predict(Xte_s))

    # Compact RF for browser: depth/leaf capped for a small JSON export.
    rf = RandomForestRegressor(
        n_estimators=32,
        max_features=0.5,
        min_samples_leaf=3,
        max_depth=8,
        random_state=SEED,
        n_jobs=-1,
    )
    rf.fit(Xtr, ytr)
    rf_test = metrics(yte, rf.predict(Xte))

    # Also report full-protocol reference from attached results.json if present
    ref_path = ROOT / "datasets" / "uci_yeh" / "results.json"
    reference = None
    if ref_path.exists():
        ref = json.loads(ref_path.read_text())
        reference = ref["yeh_grouped_by_input"]["grouped_by_input"]["primary"]["random_forest"]

    # Export compact RF as list of shallow trees (value at leaves)
    trees = []
    for est in rf.estimators_:
        t = est.tree_
        trees.append(
            {
                "children_left": t.children_left.tolist(),
                "children_right": t.children_right.tolist(),
                "feature": t.feature.tolist(),
                "threshold": t.threshold.tolist(),
                "value": t.value[:, 0, 0].tolist(),
            }
        )

    payload = {
        "version": 1,
        "dataset": "UCI Concrete Compressive Strength (Yeh 1998)",
        "citation": "Yeh, I-C. (1998). Cement and Concrete Research, 28(12), 1797–1808.",
        "scope": "Maps mix proportions + age → scalar compressive strength f_c (MPa). Does not generate stress–strain curves or claim virtual-UTM Sim-to-Real fidelity.",
        "protocol": {
            "seed": SEED,
            "split": "GroupShuffleSplit by identical 8-D input vector, test_size=0.2",
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "groups_train": int(len(np.unique(gtr))),
            "groups_test": int(len(np.unique(groups[test_idx]))),
        },
        "feature_names": FEATURE_NAMES,
        "feature_units": ["kg/m3"] * 7 + ["day"],
        "xls_columns": [str(c) for c in cols],
        "ridge": {
            "alpha": best_alpha,
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "coef": ridge.coef_.tolist(),
            "intercept": float(ridge.intercept_),
            "held_out": ridge_test,
        },
        "random_forest_compact": {
            "n_estimators": 32,
            "max_features": 0.5,
            "min_samples_leaf": 3,
            "max_depth": 8,
            "held_out": rf_test,
            "trees": trees,
            "note": "Compact export for browser demo; metrics are for THIS compact model on the same holdout, not a claim of identity with the 500-tree study model.",
        },
        "study_reference_rf500_held_out": reference,
        "default_model": "random_forest_compact",
        "sha256_xls": hashlib.sha256(XLS.read_bytes()).hexdigest(),
    }

    OUT_TS.parent.mkdir(parents=True, exist_ok=True)
    OUT_DEMO.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"))
    OUT_TS.write_text(text)
    OUT_DEMO.write_text(text)
    # Ridge-only slim payload for single-file HTML embedding
    slim = {
        "version": 1,
        "dataset": payload["dataset"],
        "citation": payload["citation"],
        "scope": payload["scope"],
        "protocol": payload["protocol"],
        "feature_names": FEATURE_NAMES,
        "ridge": payload["ridge"],
        "study_reference_rf500_held_out": reference,
        "default_model": "ridge",
        "sha256_xls": payload["sha256_xls"],
    }
    (ROOT / "demo" / "yehMixPredictor.ridge.json").write_text(json.dumps(slim, separators=(",", ":")))
    print(
        json.dumps(
            {
                "ridge": ridge_test,
                "rf_compact": rf_test,
                "alpha": best_alpha,
                "bytes": OUT_TS.stat().st_size,
                "out": str(OUT_TS),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

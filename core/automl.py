"""A small AutoML engine: detects the task, builds preprocessing, cross-validates
several models, picks the best and explains it with feature importance."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .profiling import column_types


def detect_task(y: pd.Series) -> str:
    if not pd.api.types.is_numeric_dtype(y):
        return "classification"
    nun = y.nunique(dropna=True)
    if nun <= 15 and np.allclose(y.dropna() % 1, 0):
        return "classification"
    return "regression"


def _models(task: str):
    if task == "classification":
        return {
            "Logistic Regression": LogisticRegression(max_iter=2000),
            "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
            "Gradient Boosting": GradientBoostingClassifier(random_state=42),
            "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
        }
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
        "K-Nearest Neighbors": KNeighborsRegressor(n_neighbors=7),
    }


def select_features(df: pd.DataFrame, target: str) -> tuple[list[str], list[str], list[str]]:
    """Return (numeric_features, categorical_features, dropped_columns)."""
    types = column_types(df)
    num, cat, dropped = [], [], []
    for c in df.columns:
        if c == target:
            continue
        t = types[c]
        if t == "numeric" or (t == "boolean" and pd.api.types.is_numeric_dtype(df[c])):
            num.append(c)
        elif t in ("categorical", "boolean"):
            cat.append(c)
        else:
            dropped.append(c)  # ids, free text, datetimes
    return num, cat, dropped


def build_preprocessor(num: list[str], cat: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=20))]), cat),
    ])


def run_automl(df: pd.DataFrame, target: str, max_rows: int = 5000, cv_folds: int = 5,
               progress=None) -> dict:
    data = df.dropna(subset=[target]).copy()
    if len(data) > max_rows:
        data = data.sample(max_rows, random_state=42)
    task = detect_task(data[target])
    num, cat, dropped = select_features(data, target)
    if not num and not cat:
        raise ValueError("No usable feature columns found for this target.")
    X = data[num + cat]
    y = data[target]
    label_encoder = None
    if task == "classification":
        if y.value_counts().min() < 2:
            keep = y.map(y.value_counts()) >= 2
            X, y = X[keep], y[keep]
        label_encoder = LabelEncoder()
        y = pd.Series(label_encoder.fit_transform(y.astype(str)), index=y.index)
        splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        scoring = {"accuracy": "accuracy", "f1_macro": "f1_macro"}
        primary = "f1_macro"
    else:
        splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        scoring = {"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"}
        primary = "r2"

    board = []
    models = _models(task)
    for i, (name, model) in enumerate(models.items()):
        if progress:
            progress(i / len(models), f"Cross-validating {name}...")
        pipe = Pipeline([("prep", build_preprocessor(num, cat)), ("model", model)])
        t0 = time.time()
        res = cross_validate(pipe, X, y, cv=splitter, scoring=scoring, n_jobs=1, error_score="raise")
        row = {"model": name}
        for k in scoring:
            vals = res[f"test_{k}"]
            if k in ("rmse", "mae"):
                vals = -vals
            row[k] = float(np.mean(vals))
            row[f"{k}_std"] = float(np.std(vals))
        row["fit_seconds"] = round(time.time() - t0, 2)
        board.append(row)
    leaderboard = pd.DataFrame(board).sort_values(primary, ascending=False).reset_index(drop=True)
    best_name = leaderboard.loc[0, "model"]
    if progress:
        progress(0.9, f"Training final {best_name} model...")

    strat = y if task == "classification" else None
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=strat)
    best = Pipeline([("prep", build_preprocessor(num, cat)), ("model", _models(task)[best_name])])
    best.fit(X_tr, y_tr)
    pred = best.predict(X_te)
    test = {}
    extra = {}
    if task == "classification":
        test["accuracy"] = accuracy_score(y_te, pred)
        test["f1_macro"] = f1_score(y_te, pred, average="macro")
        labels = list(label_encoder.classes_)
        extra["confusion"] = pd.DataFrame(confusion_matrix(y_te, pred, labels=range(len(labels))),
                                          index=labels, columns=labels)
    else:
        test["r2"] = r2_score(y_te, pred)
        test["rmse"] = float(np.sqrt(mean_squared_error(y_te, pred)))
        test["mae"] = mean_absolute_error(y_te, pred)
        extra["pred_vs_actual"] = pd.DataFrame({"actual": y_te.values, "predicted": pred})

    # permutation importance on raw input columns -> model-agnostic explanation
    n_imp = min(len(X_te), 1000)
    pi = permutation_importance(best, X_te.iloc[:n_imp], y_te.iloc[:n_imp], n_repeats=5, random_state=42,
                                scoring="f1_macro" if task == "classification" else "r2")
    importance = (pd.DataFrame({"feature": X.columns, "importance": pi.importances_mean})
                  .sort_values("importance", ascending=False).reset_index(drop=True))
    if progress:
        progress(1.0, "Done")
    return {
        "task": task, "target": target, "primary_metric": primary, "leaderboard": leaderboard,
        "best_name": best_name, "best_model": best, "test_metrics": test, "importance": importance,
        "features_numeric": num, "features_categorical": cat, "dropped": dropped,
        "label_encoder": label_encoder, "n_rows": len(X), **extra,
    }


def predict_one(result: dict, values: dict):
    X = pd.DataFrame([values])[result["features_numeric"] + result["features_categorical"]]
    model = result["best_model"]
    pred = model.predict(X)[0]
    proba = None
    if result["task"] == "classification":
        if hasattr(model, "predict_proba"):
            p = model.predict_proba(X)[0]
            proba = dict(zip(result["label_encoder"].classes_, p))
        pred = result["label_encoder"].inverse_transform([int(pred)])[0]
    return pred, proba

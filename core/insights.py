"""Automatic insight generation plus unsupervised ML (anomaly detection, clustering)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .profiling import categorical_columns, column_types, datetime_columns, numeric_columns


def auto_insights(df: pd.DataFrame, max_items: int = 15) -> list[dict]:
    """Scan the dataset and return a ranked list of {level, title, detail} insights."""
    out: list[dict] = []
    num = numeric_columns(df)
    cat = categorical_columns(df)
    types = column_types(df)

    # 1. strong correlations
    if len(num) >= 2:
        corr = df[num].corr(numeric_only=True)
        pairs = []
        for i, a in enumerate(num):
            for b in num[i + 1:]:
                r = corr.loc[a, b]
                if pd.notna(r) and abs(r) >= 0.6:
                    pairs.append((abs(r), a, b, r))
        for _, a, b, r in sorted(pairs, reverse=True)[:4]:
            direction = "rises" if r > 0 else "falls"
            out.append({
                "level": "strong" if abs(r) >= 0.8 else "notable",
                "title": f"'{a}' and '{b}' are strongly correlated (r = {r:.2f})",
                "detail": f"When '{a}' goes up, '{b}' usually {direction}. "
                          + ("They may carry redundant information for modelling." if abs(r) >= 0.9 else ""),
            })

    # 2. skewed distributions
    for c in num:
        s = df[c].dropna()
        if len(s) > 10:
            sk = s.skew()
            if abs(sk) >= 1.5:
                side = "right (a few very large values)" if sk > 0 else "left (a few very small values)"
                out.append({"level": "info", "title": f"'{c}' is heavily skewed to the {side.split(' ')[0]}",
                            "detail": f"Skewness = {sk:.2f}, skewed {side}. The median ({s.median():.3g}) "
                                      f"describes a typical value better than the mean ({s.mean():.3g}). "
                                      "A log transform may help models."})

    # 3. outliers
    for c in num:
        s = df[c].dropna()
        if len(s) < 10:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr <= 0:
            continue
        n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        pct = 100 * n_out / len(s)
        if pct >= 2:
            out.append({"level": "warning", "title": f"{n_out} outliers in '{c}' ({pct:.1f}% of rows)",
                        "detail": f"Values outside [{q1 - 1.5*iqr:.3g}, {q3 + 1.5*iqr:.3g}] (1.5 x IQR rule). "
                                  "Check whether they are errors or genuine extreme cases."})

    # 4. missing data
    miss = df.isna().mean().sort_values(ascending=False)
    for c, m in miss.items():
        if m >= 0.05:
            out.append({"level": "warning", "title": f"'{c}' is {100*m:.1f}% missing",
                        "detail": "Consider imputing, or dropping the column if it is mostly empty."})

    # 5. dominant categories / imbalance
    for c in cat:
        vc = df[c].value_counts(normalize=True, dropna=True)
        if len(vc) >= 2 and vc.iloc[0] >= 0.7:
            out.append({"level": "info", "title": f"'{c}' is dominated by '{vc.index[0]}' ({100*vc.iloc[0]:.0f}%)",
                        "detail": "Imbalanced category - if this is a prediction target, use stratified "
                                  "splits and F1 rather than plain accuracy."})

    # 6. best category per numeric (group effects)
    if cat and num:
        best = None
        for c in cat:
            if df[c].nunique() < 2 or df[c].nunique() > 15:
                continue
            for n in num:
                g = df.groupby(c, observed=True)[n].mean()
                overall = df[n].mean()
                if overall == 0 or pd.isna(overall) or g.empty:
                    continue
                spread = (g.max() - g.min()) / abs(overall)
                if best is None or spread > best[0]:
                    best = (spread, c, n, g.idxmax(), g.max(), g.idxmin(), g.min())
        if best and best[0] > 0.2:
            _, c, n, hi_k, hi_v, lo_k, lo_v = best
            out.append({"level": "notable", "title": f"'{n}' differs a lot across '{c}'",
                        "detail": f"Highest average for '{hi_k}' ({hi_v:.3g}), lowest for '{lo_k}' ({lo_v:.3g})."})

    # 7. time trend
    dts = datetime_columns(df)
    if dts and num:
        d = dts[0]
        n_trends = 0
        for n in num:
            if n_trends >= 3:
                break
            ts = df[[d, n]].dropna().set_index(d)[n].resample("ME").mean().dropna()
            if len(ts) >= 4:
                x = np.arange(len(ts))
                slope = np.polyfit(x, ts.values, 1)[0]
                change = 100 * slope * len(ts) / abs(ts.mean()) if ts.mean() else 0
                if abs(change) >= 10:
                    trend = "an upward" if slope > 0 else "a downward"
                    n_trends += 1
                    out.append({"level": "notable", "title": f"'{n}' shows {trend} trend over time",
                                "detail": f"Monthly average changed about {change:+.0f}% across "
                                          f"{ts.index.min():%b %Y} to {ts.index.max():%b %Y}."})

    # 8. id / constant columns
    for c, t in types.items():
        if t == "id":
            out.append({"level": "info", "title": f"'{c}' looks like an identifier",
                        "detail": "Every value is unique - exclude it from modelling."})
        if df[c].nunique(dropna=True) <= 1:
            out.append({"level": "warning", "title": f"'{c}' is constant",
                        "detail": "It has only one value and carries no information."})

    rank = {"strong": 0, "warning": 1, "notable": 2, "info": 3}
    out.sort(key=lambda d: rank.get(d["level"], 9))
    return out[:max_items]


def _numeric_matrix(df: pd.DataFrame, cols: list[str]):
    X = SimpleImputer(strategy="median").fit_transform(df[cols])
    return StandardScaler().fit_transform(X)


def detect_anomalies(df: pd.DataFrame, contamination: float = 0.03, cols: list[str] | None = None):
    """Isolation Forest over numeric columns. Returns df with anomaly_score and is_anomaly."""
    cols = cols or numeric_columns(df)
    if len(cols) == 0:
        raise ValueError("Anomaly detection needs at least one numeric column.")
    X = _numeric_matrix(df, cols)
    model = IsolationForest(contamination=contamination, random_state=42, n_estimators=200)
    labels = model.fit_predict(X)
    out = df.copy()
    out["anomaly_score"] = -model.score_samples(X)  # higher = more anomalous
    out["is_anomaly"] = labels == -1
    pca = PCA(n_components=2, random_state=42).fit_transform(X) if len(cols) >= 2 else np.c_[X[:, 0], np.zeros(len(X))]
    out["_pc1"], out["_pc2"] = pca[:, 0], pca[:, 1]
    return out, cols


def cluster(df: pd.DataFrame, k: int | None = None, cols: list[str] | None = None, max_k: int = 8):
    """K-Means segmentation. If k is None the best k (2..max_k) is chosen by silhouette score."""
    cols = cols or numeric_columns(df)
    if len(cols) < 2:
        raise ValueError("Clustering needs at least two numeric columns.")
    X = _numeric_matrix(df, cols)
    sample = X if len(X) <= 3000 else X[np.random.RandomState(0).choice(len(X), 3000, replace=False)]
    scores = {}
    if k is None:
        for kk in range(2, min(max_k, len(sample) - 1) + 1):
            lab = KMeans(n_clusters=kk, n_init=10, random_state=42).fit_predict(sample)
            scores[kk] = silhouette_score(sample, lab)
        k = max(scores, key=scores.get)
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    out = df.copy()
    out["cluster"] = km.labels_.astype(str)
    pca = PCA(n_components=2, random_state=42).fit_transform(X)
    out["_pc1"], out["_pc2"] = pca[:, 0], pca[:, 1]
    profile = out.groupby("cluster")[cols].mean().round(3)
    profile.insert(0, "size", out["cluster"].value_counts().sort_index())
    return out, k, scores, profile, cols

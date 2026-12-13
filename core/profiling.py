"""Dataset profiling: type inference, column summaries and a data-quality score."""
from __future__ import annotations

import numpy as np
import pandas as pd


def infer_column_type(s: pd.Series) -> str:
    """Return a semantic type: numeric, categorical, datetime, boolean, text or id."""
    n = len(s)
    non_null = s.dropna()
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    nunique = non_null.nunique()
    if pd.api.types.is_numeric_dtype(s):
        if nunique == 2:
            return "boolean"
        # Integer column where every value is unique -> probably an identifier
        if n > 50 and nunique == len(non_null) and pd.api.types.is_integer_dtype(s):
            return "id"
        return "numeric"
    # object / string / category
    if n > 50 and nunique == len(non_null) and nunique > 0:
        avg_len = non_null.astype(str).str.len().mean()
        return "text" if avg_len > 30 else "id"
    if nunique <= max(20, int(0.05 * max(n, 1))):
        return "categorical"
    avg_len = non_null.astype(str).str.len().mean() if len(non_null) else 0
    return "text" if avg_len > 30 else "categorical"


def column_types(df: pd.DataFrame) -> dict[str, str]:
    return {c: infer_column_type(df[c]) for c in df.columns}


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c, t in column_types(df).items() if t == "numeric"]


def categorical_columns(df: pd.DataFrame) -> list[str]:
    return [c for c, t in column_types(df).items() if t in ("categorical", "boolean")]


def datetime_columns(df: pd.DataFrame) -> list[str]:
    return [c for c, t in column_types(df).items() if t == "datetime"]


def overview(df: pd.DataFrame) -> dict:
    total_cells = df.shape[0] * df.shape[1]
    missing = int(df.isna().sum().sum())
    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing_cells": missing,
        "missing_pct": round(100 * missing / total_cells, 2) if total_cells else 0.0,
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_kb": round(df.memory_usage(deep=True).sum() / 1024, 1),
    }


def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    types = column_types(df)
    rows = []
    for c in df.columns:
        s = df[c]
        row = {
            "column": c,
            "dtype": str(s.dtype),
            "semantic_type": types[c],
            "missing_%": round(100 * s.isna().mean(), 2),
            "unique": int(s.nunique(dropna=True)),
        }
        if types[c] == "numeric":
            row.update(
                mean=round(float(s.mean()), 3),
                std=round(float(s.std()), 3),
                min=float(s.min()),
                max=float(s.max()),
                skew=round(float(s.skew()), 2) if s.notna().sum() > 2 else np.nan,
            )
        else:
            top = s.mode(dropna=True)
            row["top_value"] = str(top.iloc[0]) if len(top) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def quality_score(df: pd.DataFrame) -> tuple[int, list[str]]:
    """A 0-100 data-quality score with the reasons for every deduction."""
    if df.empty:
        return 0, ["Dataset is empty."]
    score = 100.0
    reasons = []
    ov = overview(df)
    if ov["missing_pct"] > 0:
        pen = min(30, ov["missing_pct"] * 1.5)
        score -= pen
        reasons.append(f"{ov['missing_pct']}% of cells are missing (-{pen:.0f})")
    dup_pct = 100 * ov["duplicate_rows"] / max(ov["rows"], 1)
    if dup_pct > 0:
        pen = min(15, dup_pct * 2)
        score -= pen
        reasons.append(f"{ov['duplicate_rows']} duplicate rows (-{pen:.0f})")
    const_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if const_cols:
        pen = min(10, 3 * len(const_cols))
        score -= pen
        reasons.append(f"Constant columns: {', '.join(map(str, const_cols))} (-{pen:.0f})")
    # numbers stored as text
    suspicious = []
    for c in df.select_dtypes(include="object").columns:
        sample = df[c].dropna().astype(str).head(200)
        if len(sample) and sample.str.replace(r"[\$,%\s]", "", regex=True).str.match(r"^-?\d+(\.\d+)?$").mean() > 0.8:
            suspicious.append(c)
    if suspicious:
        pen = min(15, 5 * len(suspicious))
        score -= pen
        reasons.append(f"Numbers stored as text: {', '.join(map(str, suspicious))} (-{pen:.0f})")
    # extreme outliers
    out_cols = []
    for c in numeric_columns(df):
        s = df[c].dropna()
        if len(s) < 10:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr > 0 and ((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).mean() > 0.005:
            out_cols.append(c)
    if out_cols:
        pen = min(10, 2 * len(out_cols))
        score -= pen
        reasons.append(f"Extreme outliers in: {', '.join(map(str, out_cols))} (-{pen:.0f})")
    if not reasons:
        reasons.append("No quality issues detected.")
    return int(round(max(score, 0))), reasons

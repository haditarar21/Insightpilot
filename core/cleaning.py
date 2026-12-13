"""Data-cleaning operations. Each function returns (new_df, list_of_log_messages)."""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

from .profiling import numeric_columns


def standardize_column_names(df: pd.DataFrame):
    new = []
    for c in df.columns:
        n = re.sub(r"[^0-9a-zA-Z]+", "_", str(c).strip()).strip("_").lower()
        new.append(n or "column")
    # make unique
    seen: dict[str, int] = {}
    final = []
    for n in new:
        if n in seen:
            seen[n] += 1
            final.append(f"{n}_{seen[n]}")
        else:
            seen[n] = 0
            final.append(n)
    changed = sum(a != b for a, b in zip(map(str, df.columns), final))
    out = df.copy()
    out.columns = final
    return out, [f"Standardized {changed} column names to snake_case."] if changed else []


def fix_types(df: pd.DataFrame):
    """Convert text columns that really hold numbers or dates."""
    out = df.copy()
    log = []
    for c in out.select_dtypes(include=["object", "string"]).columns:
        s = out[c]
        non_null = s.dropna().astype(str)
        if non_null.empty:
            continue
        cleaned = non_null.str.replace(r"[\$,%\s]", "", regex=True)
        numeric = pd.to_numeric(cleaned, errors="coerce")
        if numeric.notna().mean() >= 0.8:
            out[c] = pd.to_numeric(s.astype(str).str.replace(r"[\$,%\s]", "", regex=True), errors="coerce")
            out.loc[s.isna(), c] = np.nan
            log.append(f"Converted '{c}' from text to numeric.")
            continue
        if non_null.str.contains(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}", regex=True).mean() >= 0.8:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(s, errors="coerce")
            if parsed.notna().mean() >= 0.8 * s.notna().mean():
                out[c] = parsed
                log.append(f"Converted '{c}' from text to datetime.")
    return out, log


def drop_duplicates(df: pd.DataFrame):
    n = int(df.duplicated().sum())
    return df.drop_duplicates().reset_index(drop=True), ([f"Removed {n} duplicate rows."] if n else [])


def drop_sparse_columns(df: pd.DataFrame, threshold: float = 0.6):
    sparse = [c for c in df.columns if df[c].isna().mean() > threshold]
    if not sparse:
        return df, []
    return df.drop(columns=sparse), [f"Dropped columns with >{int(threshold*100)}% missing: {', '.join(sparse)}."]


def impute_missing(df: pd.DataFrame, numeric_strategy: str = "median", categorical_strategy: str = "mode"):
    out = df.copy()
    log = []
    for c in out.columns:
        n_missing = int(out[c].isna().sum())
        if n_missing == 0:
            continue
        s = out[c]
        if pd.api.types.is_numeric_dtype(s):
            if numeric_strategy == "drop rows":
                continue
            val = s.mean() if numeric_strategy == "mean" else s.median()
            out[c] = s.fillna(val)
            log.append(f"Filled {n_missing} missing values in '{c}' with {numeric_strategy} ({val:.3g}).")
        elif pd.api.types.is_datetime64_any_dtype(s):
            out[c] = s.ffill().bfill()
            log.append(f"Forward-filled {n_missing} missing dates in '{c}'.")
        else:
            if categorical_strategy == "drop rows":
                continue
            if categorical_strategy == "mode" and not s.mode().empty:
                val = s.mode().iloc[0]
            else:
                val = "Unknown"
            out[c] = s.fillna(val)
            log.append(f"Filled {n_missing} missing values in '{c}' with '{val}'.")
    if "drop rows" in (numeric_strategy, categorical_strategy):
        before = len(out)
        out = out.dropna().reset_index(drop=True)
        log.append(f"Dropped {before - len(out)} rows that still had missing values.")
    return out, log


def handle_outliers(df: pd.DataFrame, method: str = "clip", factor: float = 1.5):
    """IQR-based outlier treatment: 'clip' (winsorize) or 'remove'."""
    out = df.copy()
    log = []
    mask_remove = pd.Series(False, index=out.index)
    for c in numeric_columns(out):
        s = out[c]
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0 or pd.isna(iqr):
            continue
        lo, hi = q1 - factor * iqr, q3 + factor * iqr
        is_out = (s < lo) | (s > hi)
        n = int(is_out.sum())
        if n == 0:
            continue
        if method == "clip":
            out[c] = s.clip(lo, hi)
            log.append(f"Clipped {n} outliers in '{c}' to [{lo:.3g}, {hi:.3g}].")
        else:
            mask_remove |= is_out
    if method == "remove" and mask_remove.any():
        n = int(mask_remove.sum())
        out = out[~mask_remove].reset_index(drop=True)
        log.append(f"Removed {n} rows containing outliers.")
    return out, log


def auto_clean(df: pd.DataFrame, numeric_strategy="median", categorical_strategy="mode",
               outlier_method="clip", standardize_names=True, sparse_threshold=0.6, outlier_factor=3.0):
    """One-click cleaning pipeline used by the Clean tab."""
    log: list[str] = []
    steps = []
    if standardize_names:
        steps.append(lambda d: standardize_column_names(d))
    steps += [
        fix_types,
        drop_duplicates,
        lambda d: drop_sparse_columns(d, sparse_threshold),
        lambda d: impute_missing(d, numeric_strategy, categorical_strategy),
    ]
    if outlier_method != "none":
        steps.append(lambda d: handle_outliers(d, outlier_method, outlier_factor))
    out = df
    for step in steps:
        out, msgs = step(out)
        log += msgs
    if not log:
        log.append("Dataset was already clean - no changes made.")
    return out, log

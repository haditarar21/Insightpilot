"""Offline natural-language query engine. Used when no LLM API key is configured,
so the 'Ask your data' feature always works. It recognises common analytical
intents with keyword rules and fuzzy column-name matching."""
from __future__ import annotations

import difflib
import re

import pandas as pd
import plotly.express as px

from .profiling import categorical_columns, datetime_columns, numeric_columns

AGG_WORDS = {
    "average": "mean", "avg": "mean", "mean": "mean", "median": "median", "total": "sum", "sum": "sum",
    "max": "max", "maximum": "max", "highest": "max", "largest": "max", "min": "min", "minimum": "min",
    "lowest": "min", "smallest": "min", "std": "std", "deviation": "std", "count": "count", "number": "count",
}

EXAMPLES = [
    "How many rows and columns are there?",
    "Which columns have missing values?",
    "What is the average {num}?",
    "Average {num} by {cat}",
    "Top 5 rows by {num}",
    "Show the distribution of {num}",
    "Correlation between {num} and {num2}",
    "Count by {cat}",
    "{num} over time",
    "Summary statistics",
]


def example_questions(df: pd.DataFrame) -> list[str]:
    num = numeric_columns(df) or ["value"]
    cat = categorical_columns(df) or ["category"]
    num2 = num[1] if len(num) > 1 else num[0]
    return [e.format(num=num[0], num2=num2, cat=cat[0]) for e in EXAMPLES]


def _find_columns(q: str, df: pd.DataFrame) -> list[str]:
    """Find columns mentioned in the question, in order of appearance."""
    ql = q.lower()
    found = []
    cols = sorted(map(str, df.columns), key=len, reverse=True)
    for c in cols:
        variants = {c.lower(), c.lower().replace("_", " ")}
        for v in variants:
            pos = ql.find(v)
            if pos >= 0 and c not in [f[1] for f in found]:
                found.append((pos, c))
                ql = ql.replace(v, " " * len(v))
                break
    # fuzzy match remaining words
    words = re.findall(r"[a-zA-Z_]{3,}", ql)
    lower_map = {c.lower(): c for c in cols}
    for w in words:
        m = difflib.get_close_matches(w, lower_map.keys(), n=1, cutoff=0.85)
        if m and lower_map[m[0]] not in [f[1] for f in found]:
            found.append((q.lower().find(w), lower_map[m[0]]))
    return [c for _, c in sorted(found)]


def answer(df: pd.DataFrame, question: str) -> dict:
    q = question.lower().strip()
    cols = _find_columns(question, df)
    num = numeric_columns(df)
    cat = categorical_columns(df)
    num_cols = [c for c in cols if c in num]
    cat_cols = [c for c in cols if c in cat or (c not in num)]
    agg = next((AGG_WORDS[w] for w in re.findall(r"[a-z]+", q) if w in AGG_WORDS), None)
    res = {"text": "", "table": None, "fig": None}

    if re.search(r"\b(how many|number of) (rows|records|columns)|shape|size of", q):
        res["text"] = f"The dataset has **{df.shape[0]:,} rows** and **{df.shape[1]} columns**."
        return res
    if "missing" in q or "null" in q or "empty" in q:
        m = df.isna().sum()
        m = m[m > 0].sort_values(ascending=False)
        if m.empty:
            res["text"] = "There are **no missing values** in the dataset."
        else:
            res["text"] = f"**{len(m)} columns** have missing values ({int(m.sum())} cells in total)."
            res["table"] = m.rename("missing").to_frame().assign(pct=lambda d: (100 * d.missing / len(df)).round(2))
            res["fig"] = px.bar(res["table"].reset_index(), x="index", y="missing", title="Missing values per column")
        return res
    if "duplicate" in q:
        res["text"] = f"There are **{int(df.duplicated().sum())} duplicate rows**."
        return res
    if "correlat" in q or "relationship" in q:
        if len(num_cols) >= 2:
            a, b = num_cols[:2]
            r = df[a].corr(df[b])
            strength = "strong" if abs(r) > 0.7 else "moderate" if abs(r) > 0.4 else "weak"
            res["text"] = f"The correlation between **{a}** and **{b}** is **{r:.3f}** ({strength}, {'positive' if r > 0 else 'negative'})."
            res["fig"] = px.scatter(df, x=a, y=b, trendline=None, opacity=0.6, title=f"{a} vs {b}")
        elif len(num) >= 2:
            corr = df[num].corr()
            pairs = corr.where(~pd.DataFrame(
                [[i >= j for j in range(len(num))] for i in range(len(num))], index=num, columns=num)).stack()
            top = pairs.reindex(pairs.abs().sort_values(ascending=False).index).head(5)
            res["text"] = "Strongest correlations between numeric columns:"
            res["table"] = top.rename("r").round(3).to_frame()
            res["fig"] = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                   title="Correlation matrix")
        else:
            res["text"] = "Correlation needs at least two numeric columns."
        return res
    m_top = re.search(r"\b(top|bottom|first|last)\s*(\d+)?", q)
    if m_top and num_cols:
        n = int(m_top.group(2) or 5)
        col = num_cols[0]
        small = m_top.group(1) in ("bottom",) or any(w in q for w in ("lowest", "smallest"))
        t = df.nsmallest(n, col) if small else df.nlargest(n, col)
        res["text"] = f"{'Bottom' if small else 'Top'} {n} rows by **{col}**:"
        res["table"] = t
        return res
    if ("over time" in q or "trend" in q or "by month" in q or "by date" in q) and datetime_columns(df):
        d = datetime_columns(df)[0]
        col = num_cols[0] if num_cols else (num[0] if num else None)
        if col:
            ts = df.set_index(d)[col].resample("ME").agg(agg if agg in ("sum", "mean", "median", "max", "min") else "sum")
            res["text"] = f"Monthly {agg or 'total'} of **{col}** over **{d}**."
            res["table"] = ts.to_frame()
            res["fig"] = px.line(ts.reset_index(), x=d, y=col, markers=True, title=res["text"].replace("*", ""))
            return res
    mentions_group = any(c in cat for c in cols) and bool(num_cols) and (agg or "which" in q)
    if " by " in q or " per " in q or "for each" in q or "group" in q or mentions_group:
        group = next((c for c in cols if c in cat), None) or next((c for c in cols if c not in num_cols), None)
        if group is None and cat:
            group = cat[0]
        if group is not None:
            if num_cols and agg != "count":
                col = num_cols[0]
                how = agg or "mean"
                if "which" in q and how in ("max", "min"):
                    how = "mean"
                g = df.groupby(group, observed=True)[col].agg(how).sort_values(ascending=False)
                res["text"] = (f"**{how.title()} of {col} by {group}** - highest: **{g.index[0]}** "
                               f"({g.iloc[0]:,.3g}), lowest: **{g.index[-1]}** ({g.iloc[-1]:,.3g}).")
                res["table"] = g.to_frame()
                res["fig"] = px.bar(g.reset_index(), x=group, y=col, title=f"{how.title()} of {col} by {group}")
            else:
                g = df[group].value_counts()
                res["text"] = f"**Count of rows by {group}** - most common: **{g.index[0]}** ({g.iloc[0]:,})."
                res["table"] = g.to_frame()
                res["fig"] = px.bar(g.reset_index(), x=group, y="count", title=f"Count by {group}")
            return res
    if any(w in q for w in ("distribution", "histogram", "spread")) and cols:
        col = cols[0]
        if col in num:
            s = df[col]
            res["text"] = (f"**{col}**: mean {s.mean():,.3g}, median {s.median():,.3g}, std {s.std():,.3g}, "
                           f"range {s.min():,.3g} to {s.max():,.3g}.")
            res["fig"] = px.histogram(df, x=col, marginal="box", title=f"Distribution of {col}")
        else:
            g = df[col].value_counts()
            res["text"] = f"**{col}** has {len(g)} distinct values; most common is **{g.index[0]}**."
            res["fig"] = px.bar(g.head(20).reset_index(), x=col, y="count", title=f"Distribution of {col}")
        return res
    if ("count" in q or "how many" in q) and cat_cols:
        col = cat_cols[0]
        g = df[col].value_counts()
        res["text"] = f"**{col}** has {len(g)} distinct values."
        res["table"] = g.to_frame()
        res["fig"] = px.bar(g.head(20).reset_index(), x=col, y="count", title=f"Count by {col}")
        return res
    if "unique" in q or "distinct" in q:
        col = cols[0] if cols else None
        if col:
            vals = df[col].dropna().unique()
            res["text"] = f"**{col}** has **{len(vals)} unique values**: " + ", ".join(map(str, vals[:20])) + ("..." if len(vals) > 20 else "")
            return res
    if agg and num_cols:
        col = num_cols[0]
        val = getattr(df[col], agg)()
        res["text"] = f"The **{agg}** of **{col}** is **{val:,.4g}**."
        return res
    if any(w in q for w in ("summary", "describe", "statistic", "overview")):
        res["text"] = "Summary statistics for the numeric columns:"
        res["table"] = df.describe().T.round(3)
        return res
    if cols and cols[0] in num:
        s = df[cols[0]]
        res["text"] = (f"**{cols[0]}** - mean {s.mean():,.4g}, median {s.median():,.4g}, "
                       f"min {s.min():,.4g}, max {s.max():,.4g}.")
        res["fig"] = px.histogram(df, x=cols[0], title=f"Distribution of {cols[0]}")
        return res
    res["text"] = ("I couldn't understand that question in offline mode. Try one of the example questions, "
                   "or add a free LLM API key (e.g. Groq) in the sidebar to ask anything.")
    return res

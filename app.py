"""InsightPilot - an AI-powered data analyst.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import os
import pickle
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from sklearn import datasets as skd

from core import automl, cleaning, insights, llm, nl_query, profiling, report

st.set_page_config(page_title="InsightPilot - AI Data Analyst", page_icon="🧭", layout="wide")
DATA_DIR = Path(__file__).parent / "data"
PLOT_TEMPLATE = "plotly_white"
px.defaults.template = PLOT_TEMPLATE

st.markdown("""
<style>
.block-container{padding-top:1.6rem}
.hero{background:linear-gradient(90deg,#4f46e5,#7c3aed);color:white;padding:18px 24px;border-radius:14px;margin-bottom:12px}
.hero h1{color:white;margin:0;font-size:1.9rem}.hero p{margin:4px 0 0;opacity:.9}
.ins{padding:10px 14px;border-left:5px solid #4f46e5;background:rgba(79,70,229,.06);margin:8px 0;border-radius:6px}
.ins.warning{border-color:#f59e0b;background:rgba(245,158,11,.07)}
.ins.strong{border-color:#dc2626;background:rgba(220,38,38,.06)}
.ins.info{border-color:#0ea5e9;background:rgba(14,165,233,.06)}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data loading
@st.cache_data(show_spinner=False)
def load_sample(name: str) -> pd.DataFrame:
    if name == "Retail sales (messy demo)":
        return pd.read_csv(DATA_DIR / "sample_sales.csv")
    loaders = {"Iris flowers": skd.load_iris, "Wine quality": skd.load_wine,
               "Breast cancer": skd.load_breast_cancer, "Diabetes progression": skd.load_diabetes}
    b = loaders[name](as_frame=True)
    df = b.frame.copy()
    if name != "Diabetes progression" and hasattr(b, "target_names"):
        df["target"] = df["target"].map(dict(enumerate(b.target_names)))
    return df


@st.cache_data(show_spinner=False)
def read_upload(data: bytes, filename: str) -> pd.DataFrame:
    import io
    if filename.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data))
    if filename.lower().endswith(".json"):
        return pd.read_json(io.BytesIO(data))
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=enc, sep=None, engine="python")
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not read file")


def set_dataset(df: pd.DataFrame, name: str):
    if st.session_state.get("dataset_name") != name:
        st.session_state.update(raw_df=df, df=df.copy(), dataset_name=name, clean_log=[], automl=None,
                                chat=[], summary=None, anomalies=None, clusters=None)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 🧭 InsightPilot")
    st.caption("Your AI data analyst - upload data, get answers.")
    src = st.radio("Data source", ["Sample dataset", "Upload a file"], horizontal=True)
    if src == "Upload a file":
        up = st.file_uploader("CSV, Excel or JSON", type=["csv", "xlsx", "xls", "json", "txt"])
        if up is not None:
            try:
                set_dataset(read_upload(up.getvalue(), up.name), up.name)
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not read file: {e}")
    else:
        sample = st.selectbox("Choose a sample", ["Retail sales (messy demo)", "Iris flowers", "Wine quality",
                                                  "Breast cancer", "Diabetes progression"])
        set_dataset(load_sample(sample), sample)

    st.divider()
    st.markdown("### 🤖 AI engine")
    provider = st.selectbox("LLM provider", list(llm.PROVIDERS) + ["None (offline mode)"])
    client = None
    if provider != "None (offline mode)":
        cfg = llm.PROVIDERS[provider]
        default_key = os.getenv(cfg["env"], "") if cfg["env"] else ""
        try:
            default_key = default_key or st.secrets.get(cfg["env"], "")
        except Exception:  # noqa: BLE001 - no secrets file
            pass
        model = st.text_input("Model", cfg["model"])
        key = st.text_input("API key", default_key, type="password",
                            help="Groq offers a free key at console.groq.com. Not needed for Ollama.")
        if key or provider.startswith("Ollama"):
            client = llm.LLMClient(cfg["base_url"], model, key)
            st.success("AI engine ready", icon="✅")
        else:
            st.info("No key - offline engine will be used.", icon="ℹ️")
    st.session_state["client"] = client
    st.divider()
    if st.button("↺ Reset to original data", width="stretch"):
        st.session_state.update(df=st.session_state.raw_df.copy(), clean_log=[], automl=None,
                                anomalies=None, clusters=None)
        st.rerun()

# ------------------------------------------------------------------ header
st.markdown("<div class='hero'><h1>🧭 InsightPilot</h1><p>AI-powered data analyst: profile, clean, explore, "
            "model and chat with your data.</p></div>", unsafe_allow_html=True)

if "df" not in st.session_state:
    st.info("Upload a dataset or choose a sample from the sidebar to begin.")
    st.stop()

df: pd.DataFrame = st.session_state.df
name = st.session_state.dataset_name
tabs = st.tabs(["📋 Overview", "🧹 Clean", "📊 Explore", "💡 AI Insights", "🧪 AutoML", "💬 Ask your data", "📄 Report"])

# ------------------------------------------------------------------ 1. overview
with tabs[0]:
    ov = profiling.overview(df)
    score, reasons = profiling.quality_score(df)
    c = st.columns(6)
    c[0].metric("Rows", f"{ov['rows']:,}")
    c[1].metric("Columns", ov["columns"])
    c[2].metric("Missing cells", f"{ov['missing_pct']}%")
    c[3].metric("Duplicate rows", ov["duplicate_rows"])
    c[4].metric("Memory", f"{ov['memory_kb']} KB")
    c[5].metric("Quality score", f"{score}/100")
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Preview")
        st.dataframe(df.head(50), width="stretch", height=300)
    with right:
        st.subheader("Data-quality check")
        st.progress(score / 100)
        for r in reasons:
            st.markdown(f"- {r}")
    st.subheader("Column profile")
    st.dataframe(profiling.column_summary(df), width="stretch", hide_index=True)
    miss = df.isna().mean().mul(100).round(2)
    if miss.sum() > 0:
        mdf = miss[miss > 0].sort_values(ascending=False).rename_axis("column").reset_index(name="% missing")
        fig = px.bar(mdf, x="column", y="% missing", title="Missing values by column")
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ 2. clean
with tabs[1]:
    st.subheader("One-click smart cleaning")
    st.caption("InsightPilot detects and fixes common problems. Every action is logged so the process is reproducible.")
    c1, c2, c3 = st.columns(3)
    num_strat = c1.selectbox("Numeric missing values", ["median", "mean", "drop rows"])
    cat_strat = c2.selectbox("Categorical missing values", ["mode", "Unknown", "drop rows"])
    out_method = c3.selectbox("Outliers (IQR rule)", ["clip", "remove", "none"])
    c4, c5, c6 = st.columns(3)
    out_factor = c6.select_slider("Outlier strictness (x IQR)", [1.5, 2.0, 3.0, 5.0], value=3.0,
                                  help="1.5 = classic rule (strict), 3.0 = only extreme values")
    std_names = c4.checkbox("Standardize column names (snake_case)", value=True)
    sparse = c5.slider("Drop columns missing more than", 0.3, 1.0, 0.6, 0.05, format="%.2f")
    if st.button("✨ Clean my data", type="primary"):
        before = profiling.quality_score(df)[0]
        new_df, log = cleaning.auto_clean(df, num_strat, cat_strat, out_method, std_names, sparse, out_factor)
        st.session_state.df = new_df
        st.session_state.clean_log = st.session_state.clean_log + log
        st.session_state.automl = None
        after = profiling.quality_score(new_df)[0]
        st.session_state["last_clean"] = (before, after, df.shape, new_df.shape)
        st.rerun()
    if st.session_state.get("last_clean") and st.session_state.clean_log:
        b, a, s0, s1 = st.session_state.last_clean
        m = st.columns(3)
        m[0].metric("Quality score", f"{a}/100", f"{a - b:+d}")
        m[1].metric("Rows", f"{s1[0]:,}", f"{s1[0] - s0[0]:+,}")
        m[2].metric("Columns", s1[1], f"{s1[1] - s0[1]:+d}")
    if st.session_state.clean_log:
        st.markdown("#### Cleaning log")
        for i, line in enumerate(st.session_state.clean_log, 1):
            st.markdown(f"{i}. {line}")
        st.download_button("⬇️ Download cleaned CSV", df.to_csv(index=False).encode(), f"cleaned_{Path(name).stem}.csv",
                            "text/csv")
    with st.expander("Manual tools"):
        drop = st.multiselect("Drop columns", list(df.columns))
        if st.button("Drop selected columns") and drop:
            st.session_state.df = df.drop(columns=drop)
            st.session_state.clean_log.append(f"Manually dropped columns: {', '.join(map(str, drop))}.")
            st.rerun()

# ------------------------------------------------------------------ 3. explore
with tabs[2]:
    num = profiling.numeric_columns(df)
    cat = profiling.categorical_columns(df)
    dts = profiling.datetime_columns(df)
    st.subheader("Univariate analysis")
    col = st.selectbox("Column", list(df.columns), key="uni_col")
    a, b = st.columns([2, 1])
    if col in num:
        a.plotly_chart(px.histogram(df, x=col, marginal="box", nbins=40, title=f"Distribution of {col}"),
                       width="stretch")
        b.dataframe(df[col].describe().round(3).to_frame(), width="stretch")
    else:
        vc = df[col].astype(str).value_counts().head(25).reset_index()
        a.plotly_chart(px.bar(vc, x=col, y="count", title=f"Top values of {col}"), width="stretch")
        b.dataframe(vc, width="stretch", hide_index=True)

    st.subheader("Bivariate analysis")
    c1, c2, c3, c4 = st.columns(4)
    all_cols = list(df.columns)
    x = c1.selectbox("X axis", all_cols, index=all_cols.index(num[0]) if num else 0)
    y = c2.selectbox("Y axis", all_cols, index=all_cols.index(num[1]) if len(num) > 1 else 0)
    color = c3.selectbox("Color by", ["(none)"] + cat)
    kind = c4.selectbox("Chart", ["scatter", "box", "bar (mean)", "line"])
    color_arg = None if color == "(none)" else color
    plot_df = df if len(df) <= 5000 else df.sample(5000, random_state=0)
    try:
        if kind == "scatter":
            fig = px.scatter(plot_df, x=x, y=y, color=color_arg, opacity=0.65)
        elif kind == "box":
            fig = px.box(plot_df, x=x, y=y, color=color_arg)
        elif kind == "bar (mean)":
            g = df.groupby([x] + ([color_arg] if color_arg else []), observed=True)[y].mean().reset_index()
            fig = px.bar(g, x=x, y=y, color=color_arg, barmode="group")
        else:
            g = df.sort_values(x)
            fig = px.line(g, x=x, y=y, color=color_arg)
        st.plotly_chart(fig, width="stretch")
    except Exception as e:  # noqa: BLE001
        st.warning(f"Can't draw that combination: {e}")

    if len(num) >= 2:
        st.subheader("Correlation heatmap")
        method = st.radio("Method", ["pearson", "spearman"], horizontal=True)
        corr = df[num].corr(method=method)
        st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                  aspect="auto", height=520), width="stretch")
    if dts and num:
        st.subheader("Time series")
        t1, t2, t3 = st.columns(3)
        dcol = t1.selectbox("Date column", dts)
        vcol = t2.selectbox("Value", num, key="ts_val")
        freq = t3.selectbox("Resample", {"Daily": "D", "Weekly": "W", "Monthly": "ME"}.keys(), index=2)
        f = {"Daily": "D", "Weekly": "W", "Monthly": "ME"}[freq]
        ts = df.set_index(dcol)[vcol].resample(f).sum().reset_index()
        st.plotly_chart(px.line(ts, x=dcol, y=vcol, markers=True, title=f"{vcol} ({freq.lower()} total)"),
                        width="stretch")

# ------------------------------------------------------------------ 4. AI insights
with tabs[3]:
    found = insights.auto_insights(df)
    st.subheader("Automatic insights")
    st.caption("InsightPilot scanned every column for correlations, skew, outliers, missing data, "
               "imbalance, group differences and time trends.")
    client = st.session_state.client
    if client is not None:
        if st.button("🧠 Generate AI executive summary", type="primary"):
            with st.spinner("The LLM is writing the summary..."):
                try:
                    st.session_state.summary = llm.executive_summary(client, df, found)
                except Exception as e:  # noqa: BLE001
                    st.error(f"LLM error: {e}")
        if st.session_state.summary:
            st.markdown(st.session_state.summary)
            st.divider()
    else:
        st.info("Add an LLM API key in the sidebar to also get a written AI executive summary.", icon="💡")
    icons = {"strong": "🔴", "warning": "🟠", "notable": "🟣", "info": "🔵"}
    for i in found:
        st.markdown(f"<div class='ins {i['level']}'>{icons.get(i['level'], '')} <b>{i['title']}</b><br>"
                    f"{i['detail']}</div>", unsafe_allow_html=True)
    if not found:
        st.success("No notable patterns were detected.")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("🚨 Anomaly detection")
        st.caption("Isolation Forest flags rows that look unusual compared with the rest.")
        cont = st.slider("Expected share of anomalies", 0.01, 0.15, 0.03, 0.01)
        if st.button("Find anomalies"):
            try:
                st.session_state.anomalies = insights.detect_anomalies(df, cont)
            except ValueError as e:
                st.warning(str(e))
        if st.session_state.anomalies is not None:
            res, used = st.session_state.anomalies
            st.metric("Anomalous rows", int(res.is_anomaly.sum()))
            st.plotly_chart(px.scatter(res, x="_pc1", y="_pc2", color=res.is_anomaly.map({True: "anomaly", False: "normal"}),
                                       color_discrete_map={"anomaly": "#dc2626", "normal": "#94a3b8"},
                                       hover_data=used[:5], labels={"_pc1": "PC 1", "_pc2": "PC 2", "color": ""},
                                       title="Rows projected with PCA"), width="stretch")
            st.dataframe(res[res.is_anomaly].sort_values("anomaly_score", ascending=False)
                         .drop(columns=["_pc1", "_pc2"]).head(20), width="stretch")
    with right:
        st.subheader("🧩 Customer / row segmentation")
        st.caption("K-Means clustering; the best number of clusters is picked by silhouette score.")
        auto_k = st.checkbox("Choose k automatically", value=True)
        k = None if auto_k else st.slider("Number of clusters", 2, 10, 3)
        if st.button("Find segments"):
            try:
                with st.spinner("Clustering..."):
                    st.session_state.clusters = insights.cluster(df, k)
            except ValueError as e:
                st.warning(str(e))
        if st.session_state.clusters is not None:
            res, kk, scores, prof, used = st.session_state.clusters
            st.metric("Segments found", kk)
            st.plotly_chart(px.scatter(res, x="_pc1", y="_pc2", color="cluster", opacity=0.7,
                                       labels={"_pc1": "PC 1", "_pc2": "PC 2"}, title="Segments (PCA view)"),
                            width="stretch")
            if scores:
                st.plotly_chart(px.line(x=list(scores), y=list(scores.values()), markers=True, height=250,
                                        labels={"x": "k", "y": "silhouette"}, title="Silhouette by k"),
                                width="stretch")
            st.markdown("**Segment profiles (mean values)**")
            st.dataframe(prof, width="stretch")

# ------------------------------------------------------------------ 5. AutoML
with tabs[4]:
    st.subheader("AutoML - predict any column")
    st.caption("Pick a target. InsightPilot detects classification vs regression, builds preprocessing, "
               "cross-validates several models and explains the winner.")
    target = st.selectbox("Target column", list(df.columns), index=len(df.columns) - 1)
    t = automl.detect_task(df[target].dropna())
    st.markdown(f"Detected task: **{t}**")
    if st.button("🚀 Train models", type="primary"):
        bar = st.progress(0.0, "Starting...")
        try:
            st.session_state.automl = automl.run_automl(df, target, progress=lambda p, m: bar.progress(min(p, 1.0), m))
        except Exception as e:  # noqa: BLE001
            st.error(f"AutoML failed: {e}")
        bar.empty()
    r = st.session_state.automl
    if r and r["target"] == target:
        st.success(f"Best model: **{r['best_name']}** (trained on {r['n_rows']:,} rows)")
        mcols = st.columns(len(r["test_metrics"]))
        for c_, (k_, v_) in zip(mcols, r["test_metrics"].items()):
            c_.metric(f"Test {k_}", f"{v_:.4f}")
        st.markdown("#### Leaderboard (5-fold cross-validation)")
        st.dataframe(r["leaderboard"].round(4), width="stretch", hide_index=True)
        st.plotly_chart(px.bar(r["leaderboard"], x="model", y=r["primary_metric"], color="model",
                               error_y=f"{r['primary_metric']}_std", title=f"CV {r['primary_metric']} by model"),
                        width="stretch")
        a, b = st.columns(2)
        imp = r["importance"].head(12).iloc[::-1]
        a.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h",
                              title="What drives the prediction (permutation importance)"), width="stretch")
        if r["task"] == "classification":
            b.plotly_chart(px.imshow(r["confusion"], text_auto=True, color_continuous_scale="Blues",
                                     labels={"x": "Predicted", "y": "Actual"}, title="Confusion matrix (test set)"),
                           width="stretch")
        else:
            pva = r["pred_vs_actual"]
            fig = px.scatter(pva, x="actual", y="predicted", opacity=0.6, title="Predicted vs actual (test set)")
            lo, hi = pva.min().min(), pva.max().max()
            fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash", color="gray"))
            b.plotly_chart(fig, width="stretch")
        if r["dropped"]:
            st.caption(f"Excluded from features (ids, dates or free text): {', '.join(map(str, r['dropped']))}")

        st.markdown("#### 🔮 Try a prediction")
        with st.form("predict"):
            vals = {}
            fc = st.columns(3)
            for i, f in enumerate(r["features_numeric"] + r["features_categorical"]):
                box = fc[i % 3]
                if f in r["features_numeric"]:
                    vals[f] = box.number_input(f, value=float(df[f].median()))
                else:
                    opts = df[f].dropna().astype(str).unique().tolist()
                    vals[f] = box.selectbox(f, opts)
            if st.form_submit_button("Predict"):
                pred, proba = automl.predict_one(r, vals)
                st.success(f"Predicted **{target}**: **{pred if isinstance(pred, str) else round(float(pred), 4)}**")
                if proba:
                    st.plotly_chart(px.bar(x=list(proba), y=list(proba.values()), labels={"x": "class", "y": "probability"},
                                           height=260), width="stretch")
        st.download_button("⬇️ Download trained model (.pkl)", pickle.dumps(r["best_model"]),
                           f"model_{target}.pkl", "application/octet-stream")

# ------------------------------------------------------------------ 6. chat
with tabs[5]:
    client = st.session_state.client
    mode = "🧠 LLM mode" if client else "⚙️ Offline mode (rule-based)"
    st.subheader("Ask questions in plain English")
    st.caption(f"{mode}. " + ("The LLM writes pandas code, which is safety-checked and run on your data."
                               if client else "Add an API key in the sidebar for open-ended questions."))
    ex = nl_query.example_questions(df)
    cols_ex = st.columns(4)
    clicked = None
    for i, q in enumerate(ex[:8]):
        if cols_ex[i % 4].button(q, key=f"ex{i}", width="stretch"):
            clicked = q
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("table") is not None:
                st.dataframe(m["table"], width="stretch")
            if m.get("fig") is not None:
                st.plotly_chart(m["fig"], width="stretch", key=f"chatfig{id(m)}")
            if m.get("code"):
                with st.expander("Generated code"):
                    st.code(m["code"], language="python")
    q = st.chat_input("e.g. Which region has the highest average profit?") or clicked
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        with st.spinner("Thinking..."):
            if client:
                try:
                    hist = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat[:-1]]
                    ans = llm.ask(client, df, q, hist)
                    if ans["error"]:
                        msg = {"role": "assistant", "content": f"⚠️ I couldn't compute that: `{ans['error']}`",
                               "code": ans["code"]}
                    else:
                        res = ans["result"]
                        table = res if isinstance(res, (pd.DataFrame, pd.Series)) else None
                        text = ans["explanation"] or (str(res) if table is None else "")
                        if table is None and res is not None and str(res) not in text:
                            text = f"**{res}**\n\n{text}"
                        msg = {"role": "assistant", "content": text, "table": table, "fig": ans["fig"], "code": ans["code"]}
                except Exception as e:  # noqa: BLE001
                    off = nl_query.answer(df, q)
                    msg = {"role": "assistant", "content": f"_(LLM unavailable: {type(e).__name__}; offline answer)_\n\n{off['text']}",
                           "table": off["table"], "fig": off["fig"]}
            else:
                off = nl_query.answer(df, q)
                msg = {"role": "assistant", "content": off["text"], "table": off["table"], "fig": off["fig"]}
        st.session_state.chat.append(msg)
        st.rerun()
    if st.session_state.chat and st.button("Clear chat"):
        st.session_state.chat = []
        st.rerun()

# ------------------------------------------------------------------ 7. report
with tabs[6]:
    st.subheader("Downloadable analysis report")
    st.caption("A standalone HTML report with overview, quality check, cleaning log, insights, charts and AutoML results.")
    if st.button("📄 Build report", type="primary"):
        with st.spinner("Building report..."):
            html_doc = report.build_report(df, name, insights.auto_insights(df), st.session_state.clean_log,
                                           st.session_state.automl, st.session_state.summary)
            st.session_state["report_html"] = html_doc
    if st.session_state.get("report_html"):
        st.download_button("⬇️ Download report (HTML)", st.session_state.report_html.encode(),
                           f"insightpilot_report_{Path(name).stem}.html", "text/html")
        components.html(st.session_state.report_html, height=700, scrolling=True)

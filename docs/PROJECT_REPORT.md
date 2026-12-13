# InsightPilot: AI-Powered Data Analyst
**Term Project, Option 2: AI-Based Data Science Tool**
**Student:** Muhammad Hadeed Ullah · **Roll No.:** MSCS26019

## 1. Problem
A typical analysis spends most of its time on repetitive work: checking data quality, cleaning, plotting, trying several models, and writing up findings. Non-programmers can't do this work at all. InsightPilot automates the routine parts of the data-science workflow and adds an AI layer, so that anyone can upload a file and get reliable answers in plain English.

## 2. Objectives
1. Profile any tabular dataset automatically and score its quality.
2. Clean it in one click, with a transparent and reproducible log.
3. Find insights automatically (statistics plus unsupervised ML).
4. Train and explain predictive models with no code (AutoML).
5. Let users ask questions in natural language (LLM with a safe execution path), and keep working offline when there is no LLM.
6. Export a shareable report.

## 3. System design
The app is a **Streamlit** front end over seven independent, testable modules (`core/`). State such as the working DataFrame, the cleaning log, AutoML results and chat history lives in `st.session_state`, so every tab works on the same cleaned data.

| Module | Responsibility |
|---|---|
| `profiling` | semantic type inference (numeric / categorical / datetime / boolean / id / text), column summary, quality score with explanations |
| `cleaning` | name standardization, type repair, de-duplication, sparse-column removal, imputation, IQR outlier treatment, one-click pipeline |
| `insights` | rule-based insight mining, Isolation Forest anomalies, K-Means segmentation with automatic *k* |
| `automl` | task detection, `ColumnTransformer` preprocessing, k-fold CV leaderboard, final fit, permutation importance, single prediction |
| `llm` | OpenAI-compatible client (Groq, Gemini, OpenAI, Ollama), prompt building, AST sandbox, self-repair loop, explanation |
| `nl_query` | offline natural-language engine (intent rules + fuzzy column matching) |
| `report` | standalone HTML report with embedded interactive charts |

## 4. AI and ML methods
* **Data-quality score:** starts at 100 and subtracts capped penalties for missing cells, duplicates, constant columns, numbers stored as text and extreme outliers (beyond 3×IQR).
* **Automatic insights:** Pearson |r| ≥ 0.6, skewness |γ| ≥ 1.5, the 1.5×IQR outlier rate, missingness ≥ 5%, category dominance ≥ 70%, the largest relative group-mean spread, and a linear trend on monthly resampled series (≥ 10% change).
* **Anomaly detection:** an Isolation Forest (200 trees, user-set contamination) on median-imputed, standardized numeric features, visualized in a PCA 2-D projection.
* **Segmentation:** K-Means with *k* ∈ [2, 8] chosen by the **silhouette score** (computed on a 3,000-row sample for speed), plus cluster mean profiles.
* **AutoML:** a classification task is detected when the target is non-numeric or has ≤ 15 integer values. Numeric features are imputed and scaled; categoricals are imputed and one-hot encoded (capped at 20 categories). Five or six models are compared with stratified or plain 5-fold CV (F1-macro / accuracy, or R² / RMSE / MAE). The best model is refit on 80% of the data and tested on the held-out 20%. The model-agnostic explanation uses **permutation importance**.
* **LLM analyst:** the prompt contains the schema, example values and `describe()` statistics, never the full data. The model returns pandas code. An **AST validator** rejects imports, dunder access, `open/exec/eval`, private attributes and file I/O methods. The code then runs with whitelisted built-ins on a copy of the data. Runtime errors are fed back for **one automatic repair attempt**. A second call explains the computed result in plain language, which grounds the answer in real numbers instead of model guesses.

## 5. Testing and evaluation
* **Module tests** on the messy demo data cover every cleaning step. The quality score improves from **83 → 100**, the 25 duplicates are removed, revenue text becomes numeric and dates are parsed.
* **AutoML sanity checks:** regression on `profit` reaches CV R² ≈ 0.97 (profit follows revenue, as designed). Classification of `category` reaches F1 ≈ 0.76, with `unit_price` correctly identified as the dominant feature.
* **Sandbox tests:** `import os`, `open()`, `df.to_csv()`, `().__class__` and `__import__` are all rejected.
* **LLM loop test** with a mock model: the first code had a wrong column name and failed. The error was fed back, the corrected code ran, and the explanation was produced.
* **UI test:** an automated browser click-through of all seven tabs, including cleaning, segmentation, anomaly detection, AutoML, chat and the report, raised no exceptions.

## 6. Limitations and future work
* Very large files (millions of rows) are sampled for AutoML (5,000 rows) and plotting. A Polars or DuckDB back end would scale further.
* The offline NL engine covers common intents only. Open-ended questions need an LLM key.
* Future additions: time-series forecasting, SHAP explanations, multi-file joins, and saving projects.

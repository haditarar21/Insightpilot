# 🧭 InsightPilot: AI-Powered Data Analyst

**InsightPilot** is an AI-powered Data Science tool. Upload any CSV, Excel or JSON file and it will **profile, clean, explore, model and explain** your data. You can also **ask questions about the data in plain English**.

> Term Project, Option 2: AI-Based Data Science Tool
> **Muhammad Hadeed Ullah** · Roll No. **MSCS26019**

| Overview | AI Insights |
|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Insights](docs/screenshots/insights.png) |
| **AutoML** | **Ask your data** |
| ![AutoML](docs/screenshots/automl.png) | ![Chat](docs/screenshots/chat.png) |

---

## ✨ Features

| Tab | What it does | AI / ML used |
|---|---|---|
| 📋 **Overview** | Rows, columns, missing cells, duplicates, memory, a **0–100 data-quality score** that explains each deduction, and a column profile with semantic types (numeric / categorical / datetime / id / text) | Rule-based type inference |
| 🧹 **Clean** | One-click smart cleaning: snake_case names, text→number and text→date conversion (`"$1,234"` → `1234`), duplicate removal, sparse-column removal, imputation (median/mean/mode), IQR outlier clipping/removal. Every action is **logged** and the cleaned CSV can be downloaded | Statistical imputation, IQR rule |
| 📊 **Explore** | Distributions (histogram + box), top categories, scatter/box/bar/line builder with colour grouping, Pearson/Spearman correlation heatmap, time-series resampling | — |
| 💡 **AI Insights** | Automatically finds strong correlations, skew, outliers, missing data, imbalance, the biggest group differences and time trends. An **LLM writes an executive summary**. **Anomaly detection** and **automatic customer segmentation** | Isolation Forest, K-Means + silhouette, PCA, LLM |
| 🧪 **AutoML** | Pick any target column. It detects classification vs regression, builds the preprocessing pipeline, **cross-validates 5–6 models**, ranks them on a leaderboard, explains the winner with **permutation feature importance**, shows a confusion matrix or predicted-vs-actual chart, offers live **what-if predictions**, and lets you download the model (`.pkl`) | scikit-learn: Logistic/Linear/Ridge, Decision Tree, Random Forest, Gradient Boosting, KNN |
| 💬 **Ask your data** | Chat with your dataset. In **LLM mode** the model writes pandas code, which is **safety-checked (AST sandbox)**, run, retried automatically if it fails, and then explained in plain English. In **offline mode** a rule-based NL engine answers common questions with tables and charts | LLM (Groq / Gemini / OpenAI / Ollama) + NL parser |
| 📄 **Report** | Builds a standalone HTML report (overview, quality, cleaning log, insights, interactive charts, AutoML results) that can be shared and works offline | — |

**The app works fully offline.** Without an API key, every feature except the LLM summary still works, and the chat switches to the offline engine.

---

## 🚀 Setup

Requires **Python 3.10+**.

```bash
# 1. Download this repository (green "Code" button -> Download ZIP) or clone it, then open the folder
cd insightpilot
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at **http://localhost:8501**. Pick **"Retail sales (messy demo)"** in the sidebar to try every feature right away.

### Turning on the LLM (optional, free)

1. Get a free API key from **Groq** (console.groq.com) or **Google AI Studio** (Gemini).
2. In the sidebar, choose the provider and paste the key. You can also set an environment variable before starting:

```bash
export GROQ_API_KEY="gsk_..."      # Windows PowerShell: $env:GROQ_API_KEY="gsk_..."
```

You can also put it in `.streamlit/secrets.toml` (this file is git-ignored):

```toml
GROQ_API_KEY = "gsk_..."
```

Any OpenAI-compatible endpoint works, including a local model with **Ollama** (`ollama run llama3.1`, no key needed). If a default model name is ever retired by the provider, type a current one into the **Model** box.

---

## 🏗️ Architecture

```
insightpilot/
├── app.py                  # Streamlit UI (7 tabs, session state)
├── core/
│   ├── profiling.py        # type inference, column summary, quality score
│   ├── cleaning.py         # cleaning operations + one-click pipeline with log
│   ├── insights.py         # auto-insights, Isolation Forest, K-Means segmentation
│   ├── automl.py           # task detection, pipelines, CV leaderboard, importance
│   ├── llm.py              # OpenAI-compatible client, prompts, AST sandbox
│   ├── nl_query.py         # offline natural-language query engine
│   └── report.py           # standalone HTML report builder
├── data/
│   ├── make_sample_data.py # generates the messy demo dataset
│   └── sample_sales.csv
├── docs/
│   ├── PROJECT_REPORT.md   # design and evaluation write-up
│   └── VIDEO_SCRIPT.md     # 3-minute narration script
└── requirements.txt
```

**How "Ask your data" works (LLM mode):**

```
question ──► prompt (schema + stats + question) ──► LLM writes pandas code
         ──► AST safety check (no imports, files, dunders, network)
         ──► restricted exec on a copy of df ──► result table / plotly chart
         ──► (on error: error is fed back, LLM fixes the code once)
         ──► LLM explains the result in plain English
```

### Safety of generated code

LLM-generated code runs only after an **AST check** that blocks `import`, `open`, `exec`, `eval`, `__dunder__` access, private attributes and file-writing methods (`to_csv`, `to_pickle`, ...). It runs with a whitelist of built-ins, on a **copy** of the data. This keeps a local tool reasonably safe. For a public multi-user deployment, run it in a container as well.

---

## 🧪 Datasets included

* **Retail sales (messy demo)**: 1,225 orders with deliberate problems (missing values, 25 duplicates, revenue stored as `"$1,234.50"` text, data-entry outliers, an upward sales trend). It is built to show every feature.
* scikit-learn classics: **Iris**, **Wine**, **Breast cancer** (classification) and **Diabetes** (regression).

## 🛠️ Tech stack

Python · Streamlit · pandas · NumPy · scikit-learn · Plotly · OpenAI-compatible LLM APIs

## 📜 License

MIT, see [LICENSE](LICENSE).

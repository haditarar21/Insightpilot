"""LLM layer: talks to any OpenAI-compatible chat API (Groq, OpenAI, Google Gemini,
local Ollama). The model writes pandas code, which is checked and run in a
restricted sandbox, then the model explains the result in plain English."""
from __future__ import annotations

import ast
import io
import re
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PROVIDERS = {
    "Groq (free tier)": {"base_url": "https://api.groq.com/openai/v1", "model": "llama-3.3-70b-versatile",
                         "env": "GROQ_API_KEY"},
    "Google Gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
                      "model": "gemini-2.0-flash", "env": "GEMINI_API_KEY"},
    "OpenAI": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini", "env": "OPENAI_API_KEY"},
    "Ollama (local)": {"base_url": "http://localhost:11434/v1", "model": "llama3.1", "env": ""},
}


class LLMClient:
    def __init__(self, base_url: str, model: str, api_key: str | None):
        from openai import OpenAI  # imported lazily so the app runs without a key
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key or "ollama", timeout=60)

    def chat(self, messages: list[dict], temperature: float = 0.1) -> str:
        r = self.client.chat.completions.create(model=self.model, messages=messages, temperature=temperature)
        return r.choices[0].message.content or ""


# ---------------------------------------------------------------- prompts
def dataset_context(df: pd.DataFrame, max_cols: int = 40) -> str:
    buf = [f"DataFrame `df` has {df.shape[0]} rows and {df.shape[1]} columns."]
    buf.append("Columns (name: dtype, #unique, example values):")
    for c in df.columns[:max_cols]:
        ex = ", ".join(map(str, df[c].dropna().unique()[:4]))
        buf.append(f"- {c}: {df[c].dtype}, {df[c].nunique()} unique, e.g. {ex}")
    num = df.select_dtypes("number")
    if not num.empty:
        buf.append("\nNumeric summary:\n" + num.describe().T.round(3).to_string())
    return "\n".join(buf)


CODE_SYSTEM = """You are InsightPilot, an expert data analyst who answers questions about a pandas DataFrame.
Write Python code that answers the user's question.
Rules:
- The data is already loaded as `df`. `pd`, `np`, `px` (plotly.express) and `go` are available.
- Do NOT import anything, read/write files, or access the network.
- Store the final answer in a variable named `result` (a DataFrame, Series, number or string).
- If a chart helps, also create a plotly figure named `fig`.
- Keep the code short. Return ONLY one ```python code block, nothing else."""

EXPLAIN_SYSTEM = """You are InsightPilot, a friendly data analyst. Explain the computed result to a
non-technical person in 2-4 sentences. Mention concrete numbers. Do not mention code."""


# ---------------------------------------------------------------- sandbox
FORBIDDEN_CALLS = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
                   "getattr", "setattr", "delattr", "input", "breakpoint", "exit", "quit", "help"}
FORBIDDEN_ATTRS = {"to_csv", "to_excel", "to_pickle", "to_parquet", "to_sql", "to_json", "to_html",
                   "read_csv", "read_pickle", "read_sql", "write_html", "write_image", "system", "popen"}

SAFE_BUILTINS = {n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n)
                 for n in ["abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list",
                           "max", "min", "print", "range", "round", "set", "sorted", "str", "sum", "tuple",
                           "zip", "isinstance", "map", "filter", "reversed", "Exception"]}


class UnsafeCodeError(Exception):
    pass


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


def check_code(code: str) -> None:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise UnsafeCodeError("Imports are not allowed.")
        if isinstance(node, ast.Name) and (node.id.startswith("__") or node.id in FORBIDDEN_CALLS):
            raise UnsafeCodeError(f"Use of '{node.id}' is not allowed.")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRS):
            raise UnsafeCodeError(f"Attribute '{node.attr}' is not allowed.")


def run_code(code: str, df: pd.DataFrame) -> dict:
    check_code(code)
    env = {"df": df.copy(), "pd": pd, "np": np, "px": px, "go": go, "__builtins__": SAFE_BUILTINS}
    out = io.StringIO()
    with redirect_stdout(out):
        exec(compile(code, "<insightpilot>", "exec"), env)  # noqa: S102 - code was AST-checked above
    return {"result": env.get("result"), "fig": env.get("fig"), "stdout": out.getvalue()}


def result_to_text(result, limit: int = 3000) -> str:
    if isinstance(result, (pd.DataFrame, pd.Series)):
        return result.head(30).to_string()[:limit]
    return str(result)[:limit]


# ---------------------------------------------------------------- high-level
def ask(client: LLMClient, df: pd.DataFrame, question: str, history: list[dict] | None = None,
        max_retries: int = 1) -> dict:
    """Question -> code -> safe execution -> explanation. Retries once on errors."""
    ctx = dataset_context(df)
    messages = [{"role": "system", "content": CODE_SYSTEM + "\n\n" + ctx}]
    for h in (history or [])[-6:]:
        messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": question})
    code, error, run = "", None, None
    for attempt in range(max_retries + 1):
        reply = client.chat(messages)
        code = extract_code(reply)
        try:
            run = run_code(code, df)
            error = None
            break
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"That code failed with: {error}. Fix it and return only code."}]
    if error:
        return {"code": code, "error": error, "result": None, "fig": None, "explanation": ""}
    explanation = client.chat([
        {"role": "system", "content": EXPLAIN_SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\nComputed result:\n{result_to_text(run['result'])}"},
    ], temperature=0.3)
    return {"code": code, "error": None, "result": run["result"], "fig": run["fig"], "explanation": explanation}


def executive_summary(client: LLMClient, df: pd.DataFrame, insights: list[dict]) -> str:
    bullets = "\n".join(f"- {i['title']}: {i['detail']}" for i in insights)
    prompt = (f"{dataset_context(df)}\n\nAutomatically detected findings:\n{bullets}\n\n"
              "Write an executive summary in markdown: (1) what this dataset is about in one sentence, "
              "(2) the 4-5 most important findings as bullets, (3) 3 recommended next analyses or "
              "business actions. Be concise and specific.")
    return client.chat([{"role": "system", "content": "You are a senior data scientist."},
                        {"role": "user", "content": prompt}], temperature=0.3)

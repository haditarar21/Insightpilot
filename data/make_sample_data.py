"""Generates data/sample_sales.csv - a deliberately messy retail dataset used for demos.
It contains missing values, duplicates, numbers stored as text and outliers so that
every cleaning feature of InsightPilot has something to fix."""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 1200
regions = ["North", "South", "East", "West"]
categories = ["Electronics", "Clothing", "Home", "Sports", "Beauty"]
channels = ["Online", "Store"]
dates = pd.date_range("2025-01-01", "2026-06-30", freq="D")

region = rng.choice(regions, n, p=[0.3, 0.25, 0.25, 0.2])
category = rng.choice(categories, n)
channel = rng.choice(channels, n, p=[0.6, 0.4])
date = rng.choice(dates, n)
base_price = {"Electronics": 420, "Clothing": 45, "Home": 120, "Sports": 80, "Beauty": 30}
unit_price = np.array([base_price[c] for c in category]) * rng.uniform(0.6, 1.4, n)
quantity = rng.poisson(3, n) + 1
discount = np.round(rng.choice([0, 0.05, 0.1, 0.15, 0.2], n), 2)
# sales grow over time (trend) and online is a bit bigger
t = (pd.to_datetime(date) - dates[0]).days / len(dates)
revenue = unit_price * quantity * (1 - discount) * (1 + 0.35 * t) * np.where(channel == "Online", 1.1, 1.0)
cost = revenue * rng.uniform(0.55, 0.75, n)
profit = revenue - cost
age = np.clip(rng.normal(36, 11, n), 18, 75).round()
satisfaction = np.clip(np.round(3.2 + 1.2 * (1 - discount * 2) * rng.uniform(0.6, 1.3, n) + rng.normal(0, 0.5, n)), 1, 5)
returned = (rng.uniform(size=n) < (0.08 + 0.1 * (satisfaction <= 2))).astype(int)

df = pd.DataFrame({
    "Order ID": [f"ORD-{100000 + i}" for i in range(n)],
    "Order Date": pd.to_datetime(date).strftime("%Y-%m-%d"),
    "Region": region, "Category": category, "Channel": channel,
    "Customer Age": age, "Unit Price": unit_price.round(2), "Quantity": quantity,
    "Discount": discount, "Revenue": revenue.round(2), "Profit": profit.round(2),
    "Satisfaction": satisfaction, "Returned": returned,
})
# --- make it messy -------------------------------------------------------
df["Revenue"] = df["Revenue"].map(lambda v: f"${v:,.2f}")           # numbers stored as text
for col, frac in [("Customer Age", 0.07), ("Satisfaction", 0.05), ("Region", 0.03), ("Discount", 0.02)]:
    idx = rng.choice(n, int(frac * n), replace=False)
    df.loc[idx, col] = np.nan
out_idx = rng.choice(n, 12, replace=False)
df.loc[out_idx, "Quantity"] = rng.integers(60, 150, 12)               # data-entry outliers
df = pd.concat([df, df.sample(25, random_state=1)], ignore_index=True)  # duplicates
df = df.sample(frac=1, random_state=3).reset_index(drop=True)

path = Path(__file__).with_name("sample_sales.csv")
df.to_csv(path, index=False)
print(f"wrote {path} with shape {df.shape}")

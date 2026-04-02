# app/ui_utils.py
import pandas as pd
import json
from pathlib import Path

def load_or_warn(path, json_load=False):
    p = Path(path)
    if not p.exists():
        return f"Missing: {p}"
    if json_load:
        return json.loads(p.read_text())
    ext = p.suffix.lower()
    if ext in [".parquet", ".pq"]:
        return pd.read_parquet(p)
    if ext in [".csv", ".txt"]:
        return pd.read_csv(p)
    try:
        return pd.read_parquet(p)
    except Exception as e:
        return f"Error loading {p}: {e}"

def nice_bytes(n):
    n = int(n)
    for unit in ['B','KB','MB','GB','TB']:
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"

def show_metrics_table(metrics):
    # metrics expected as dict of metric->value or nested structure
    import streamlit as st
    rows = []
    if isinstance(metrics, dict):
        for k, v in metrics.items():
            rows.append((k, str(v)))
    st.table(rows)

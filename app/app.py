# app/app.py
import os
import sys
import json
import pandas as pd
import streamlit as st
import subprocess
import datetime
import numpy as np
from typing import Optional

st.set_page_config(page_title="Login Anomaly Explorer", layout="wide")

# ------------ Settings ------------
DEMO_MODE = True
SAMPLE_SCORES_PATH = "data/anomaly_scores_sample.parquet"
FULL_SCORES_PATH = "data/anomaly_scores_ensemble.parquet"

FEATURE_COLS = [
    "total_logins","succ_logins","fail_logins","unique_src_computers",
    "avg_login_hour","night_logins","success_ratio",
    "proc_start_count","unique_procs","flows_out_count","bytes_sum","dns_count","unique_dns"
]

# ------------ Helpers ------------
def get_scores_path():
    if DEMO_MODE:
        return SAMPLE_SCORES_PATH if os.path.exists(SAMPLE_SCORES_PATH) else FULL_SCORES_PATH
    if os.path.exists(FULL_SCORES_PATH):
        return FULL_SCORES_PATH
    if os.path.exists(SAMPLE_SCORES_PATH):
        return SAMPLE_SCORES_PATH
    return None

@st.cache_data(show_spinner=False)
def load_scores_auto(path: Optional[str] = None) -> Optional[pd.DataFrame]:
    p = path or get_scores_path()
    if p is None:
        return None
    try:
        df = pd.read_parquet(p)
        # Ensure ensemble_score exists
        if "ensemble_score" not in df.columns:
            return None
        # Guarantee required cols exist and coerce to numeric
        for c in FEATURE_COLS:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
            else:
                df[c] = 0.0
        # coerce day to numeric where possible (but keep original)
        if "day" in df.columns:
            df["day"] = pd.to_numeric(df["day"], errors="coerce").fillna(-1).astype(int)
        df["user"] = df["user"].astype(str)
        return df
    except Exception as e:
        st.error(f"Failed to read scores file {p}: {e}")
        return None

@st.cache_data(show_spinner=False)
def compute_population_stats(df: pd.DataFrame, feature_cols):
    pop = df[feature_cols].astype(float).fillna(0.0)
    means = pop.mean()
    stds = pop.std().replace(0.0, 1.0)
    return means, stds

# ---------- Load data ----------
df_scores = load_scores_auto()
if df_scores is None:
    st.title("Login Anomaly Explorer")
    st.error("No valid scores file found. Place `anomaly_scores_ensemble.parquet` or `anomaly_scores_sample.parquet` in data/.")
    st.stop()

means, stds = compute_population_stats(df_scores, FEATURE_COLS)

# ---------- Header ----------
st.title("🔎 Login Anomaly Explorer")
st.markdown("---")
st.write(f"Loaded **{len(df_scores):,} rows** from the scores table.")
st.write("Use the controls below to inspect top anomalies and understand *why* a row was flagged.")

# ---------- Top anomalies controls ----------
st.markdown("### 🔔 Top anomalies")
top_k = st.slider("Show Top K anomalies:", 10, 5000, 50, help="How many top-scoring anomalies to display (by ensemble score).")
top_df = df_scores.sort_values("ensemble_score", ascending=False).head(top_k).reset_index(drop=True)

# Short explanation for non-technical users:
st.info("Ensemble score — a combined anomaly score built from multiple models. Higher = more unusual for that user-day.")

# show table (use width='stretch' to avoid deprecated argument)
st.dataframe(top_df, width='stretch', height=360)

st.markdown("""
**How to read the table above (for non-technical users):**  
- Each row is a *user-day* (a single user on a single day).  
- `ensemble_score` ranks how unusual the user-day is compared to the population.  
- Higher `fail_logins` or unusually high `total_logins` often push a row to the top.
""")

st.markdown("---")

# ---------- Explainability ----------
st.markdown("### 🔬 Explainability — why a row is anomalous")
# Build choices from the top K rows (safe string formatting)
choices = ["Top anomaly"]
sample_rows = top_df.head(100)
for _, r in sample_rows.iterrows():
    user = str(r.get("user", ""))
    day_val = r.get("day", "")
    # safe day formatting
    try:
        if pd.notna(day_val) and float(day_val).is_integer():
            day_str = str(int(day_val))
        else:
            day_str = str(day_val)
    except Exception:
        day_str = str(day_val)
    choices.append(f"{user} (day {day_str})")

explain_choice = st.selectbox("Explain which row:", choices)

# Select the row to explain
if explain_choice == "Top anomaly":
    row = top_df.sort_values("ensemble_score", ascending=False).iloc[0]
else:
    s = explain_choice
    u = s.split(" (day ")[0]
    d = s.split(" (day ")[1].rstrip(")")
    matches = df_scores[(df_scores["user"].astype(str) == u) & (df_scores["day"].astype(str) == str(d))]
    if matches.shape[0] == 0:
        st.warning("No exact match found in full dataset; using top anomaly instead.")
        row = top_df.sort_values("ensemble_score", ascending=False).iloc[0]
    else:
        row = matches.iloc[0]

# Safe numeric row values
row_vals = pd.Series({c: float(pd.to_numeric(row.get(c, 0), errors="coerce") or 0.0) for c in FEATURE_COLS})

# compute z-scores
z_series = ((row_vals - means) / stds).round(3)
explain_df = pd.DataFrame({
    "z_score": z_series,
    "abs_z": z_series.abs(),
    "mean": means,
    "std": stds,
})
explain_df["direction"] = explain_df["z_score"].apply(lambda v: "high" if v > 0 else ("low" if v < 0 else "neutral"))
explain_df = explain_df.sort_values("abs_z", ascending=False)

st.write(f"Explaining: user = **{row['user']}**, day = **{row['day']}**, ensemble_score = **{row['ensemble_score']}**")
st.write("**Interpretation guide (for non-technical users):**")
st.write("- `z_score` measures how far this user's feature is from the *average* user-day in standard deviations. Values > 2 (or < -2) are usually strongly unusual.")
st.write("- `direction` tells whether the value is unusually *high* or *low* compared to the population.")
st.table(explain_df[["z_score", "direction", "mean", "std"]].head(8))

st.markdown("---")

# ---------- Visuals ----------
st.markdown("### 📈 Visuals")
st.write("**Ensemble score histogram (only populated bins shown)** — shows how anomaly scores are distributed. A heavy right tail indicates a small set of user-days with much higher anomaly scores (investigate these).")

# build histogram with non-empty bins only to avoid clutter
series = df_scores["ensemble_score"].dropna().values
if len(series) == 0:
    st.write("No ensemble scores to plot.")
else:
    # choose number of bins; then drop empty bins
    hist, bin_edges = np.histogram(series, bins=50)
    nonzero = hist > 0
    hist = hist[nonzero]
    edges = bin_edges[:-1][nonzero]
    hist_df = pd.DataFrame({"bin_left": edges, "count": hist})
    hist_df["label"] = hist_df["bin_left"].apply(lambda v: f"{v:.3f}")
    # use bar_chart; supply series of counts with labels as index
    st.bar_chart(data=hist_df.set_index("label")["count"])

    # Boxplot summary (matplotlib) — a compact visualization showing spread
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.boxplot(series, vert=False, patch_artist=True)
        ax.set_yticks([])
        ax.set_xlabel("Ensemble score")
        st.pyplot(fig)
    except Exception:
        st.write("Boxplot not available (matplotlib missing).")

st.markdown("**What these visuals tell you (non-technical):**")
st.write("- Histogram: most user-days have low ensemble scores; the tall bar at left is the usual behavior. The bars on the far right are the unusual days you should check.")
st.write("- Boxplot: highlights spread and extreme values; helps confirm heavy tail behavior.")

# ---------- Precision-Recall (PR) curve block ----------
import sys, glob
pr_candidates = [
    "plots/sample_pr_curve.png",
    "plots/pr_curve.png",
    "plots/precision_recall.png",
    "plots/sample_pr_curve_sample.png",
    "plots/pr_curve_sample.png"
]

# find first existing PR image
pr_path = None
for p in pr_candidates:
    if os.path.exists(p):
        pr_path = p
        break

if pr_path:
    st.markdown("### 📊 Precision-Recall (PR) Curve")
    st.write("Precision-Recall curve shows detection quality on labeled data (higher area under PR = better).")
    try:
        # display with Streamlit's recommended width arg
        st.image(pr_path, width="stretch")
    except Exception:
        # fallback
        st.image(pr_path)
    st.success(f"Loaded PR plot: `{os.path.basename(pr_path)}`")
else:
    st.markdown("### 📊 Precision-Recall (PR) Curve")
    st.warning("No PR plot found in `plots/`.")
    col1, col2, col3 = st.columns([1,1,1])
    with col1:
        if st.button("Generate PR plot now (foreground)"):
            # run evaluate.py in foreground so the user sees errors
            st.info("Running evaluate.py in foreground — watch the terminal for output.")
            # call directly (blocks UI) — user must run in terminal for logs; here we attempt to run
            try:
                # prefer sys.executable for same python
                subprocess.run([sys.executable, "src/evaluate.py"], check=True)
                st.success("evaluate.py finished. Click Refresh PR plot to update UI.")
            except subprocess.CalledProcessError as e:
                st.error(f"evaluate.py returned error: {e}. Check terminal logs.")
    with col2:
        if st.button("Generate PR plot (background)"):
            # background launch using sys.executable to avoid PowerShell/quotes issues
            try:
                proc = subprocess.Popen([sys.executable, "src/evaluate.py"],
                                        cwd=os.getcwd(),
                                        stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL,
                                        close_fds=True)
                st.info(f"Requested background PR generation (pid {proc.pid}). Wait ~30-90s then Refresh.")
            except Exception as e:
                st.error("Failed to start background evaluate: " + str(e))
    with col3:
        if st.button("Refresh PR plot"):
            # force Streamlit to rerun and pick up new files immediately
            st.experimental_rerun()

# End PR block


# ---------- Auto-train (orchestrator) ----------
st.markdown("### ⚙️ Auto-train (orchestrator)")
st.write("Auto-train runs the pipeline (feature engineering → train models → evaluate). **Use with care** — running the full LANL dataset will take significant time and memory.")

st.write("""
**What happens if you click Start Auto-Train:**  
- The UI launches `src/auto_train_script.py` in the background (non-blocking).  
- The script creates `models/auto_train_*` with per-stage logs.  
- You can review the job manifest in the UI once the run starts.
""")

if st.button("Start Auto-Train (background)"):
    # create timestamped outdir and a job.json file immediately so UI shows started state
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    outdir = f"models/auto_train_manual_{ts}"
    os.makedirs(outdir, exist_ok=True)
    job_json = os.path.join(outdir, "job.json")
    with open(job_json, "w") as f:
        json.dump({"status": "started", "run_id": outdir}, f)

    # Launch the auto-train script as a detached background process using sys.executable.
    try:
        python_exe = os.path.abspath(sys.executable)
        proc = subprocess.Popen(
            [python_exe, "src/auto_train_script.py", "--outdir", outdir],
            cwd=os.getcwd(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True
        )
        st.success(f"Auto-train started: {outdir} (pid {proc.pid})")
    except Exception as e:
        st.error("Failed to start auto-train: " + str(e))

# show latest job manifest if available
job_dirs = sorted([d for d in os.listdir("models") if d.startswith("auto_train")], reverse=True) if os.path.exists("models") else []
if job_dirs:
    latest = os.path.join("models", job_dirs[0])
    st.write(f"Latest auto-train: {latest}")
    job_json = os.path.join(latest, "job.json")
    if os.path.exists(job_json):
        try:
            j = json.load(open(job_json))
            st.json(j)
        except Exception as e:
            st.write("Couldn't read job.json:", e)
else:
    st.write("No auto-train jobs found in models/")

st.markdown("---")

# ---------- Export ----------
st.markdown("### ⬇️ Export")
if st.button("Download top 1k anomalies CSV"):
    out = "plots/top_1000_anomalies.csv"
    top = df_scores.sort_values("ensemble_score", ascending=False).head(1000)
    top.to_csv(out, index=False)
    with open(out, "rb") as f:
        st.download_button("Click to download CSV", data=f, file_name="top_1000_anomalies.csv")

st.markdown("---")
# ---------------------------
# Upload & Score (LIVE DEMO)
# ---------------------------
st.markdown("---")
st.markdown("### 🚀 Upload & Score (live demo)")
st.write("Upload a CSV or Parquet containing **feature rows** (one row per user-day). The file must include these columns:")
st.write(", ".join(FEATURE_COLS))
st.write("If your file contains other columns (e.g. raw auth events), please preprocess them into the above features first")

uploaded = st.file_uploader("Upload file (csv or parquet)", type=["csv", "parquet", "parq", "pq"])
if uploaded is not None:
    # read file
    try:
        if uploaded.name.endswith(".csv"):
            newdf = pd.read_csv(uploaded)
        else:
            newdf = pd.read_parquet(uploaded)
    except Exception as e:
        st.error("Failed to read uploaded file: " + str(e))
        st.stop()

    st.write(f"Uploaded file: **{uploaded.name}** — rows: {len(newdf):,}")

    # quick column mapping UI if columns missing
    missing = [c for c in FEATURE_COLS if c not in newdf.columns]
    if missing:
        st.warning(f"Uploaded file is missing feature columns: {missing}")
        st.info("If the file contains similar columns but with different names, map them below. Otherwise you must upload a features file.")
        # allow mapping
        st.write("Map columns (leave blank to skip):")
        col_map = {}
        for c in FEATURE_COLS:
            opt = st.text_input(f"Map uploaded column to feature `{c}` (type exact uploaded column name)", key="map_"+c)
            if opt:
                col_map[c] = opt
        # apply mapping if provided
        for feat, src in col_map.items():
            if src and src in newdf.columns:
                newdf[feat] = newdf[src]
        # recompute missing
        missing = [c for c in FEATURE_COLS if c not in newdf.columns]
        if missing:
            st.error("Still missing feature columns: " + str(missing))
            st.stop()

    # coerce feature columns to numeric + fillna
    for c in FEATURE_COLS:
        newdf[c] = pd.to_numeric(newdf[c], errors="coerce").fillna(0.0)

    # Basic identity columns if present
    id_user = None
    id_day = None
    if "user" in newdf.columns:
        id_user = newdf["user"].astype(str)
    if "day" in newdf.columns:
        id_day = newdf["day"].astype(str)

    # Try to load a saved IsolationForest if available for better demo scoring
    demo_scores = None
    try:
        import joblib
        if os.path.exists("models/cv_group_if/if_group_final.joblib"):
            if_model = joblib.load("models/cv_group_if/if_group_final.joblib")
            # if scaler exists, apply it
            scaler_path = "models/cv_group_if/scaler_group_final.joblib"
            if os.path.exists(scaler_path):
                scaler = joblib.load(scaler_path)
                X = scaler.transform(newdf[FEATURE_COLS])
            else:
                X = newdf[FEATURE_COLS].values
            # IsolationForest decision_function higher -> less anomalous, so invert sign for anomaly score
            try:
                scores_if = -if_model.decision_function(X)
                demo_scores = scores_if
                st.success("Using saved IsolationForest (models/cv_group_if/if_group_final.joblib) for scoring.")
            except Exception:
                # fallback
                demo_scores = None
    except Exception:
        demo_scores = None

    # If IF not available, use z-score proxy
    if demo_scores is None:
        st.info("Using demo z-score based scoring (interpretable proxy) — useful when saved models are not available.")
        # use population means/stds from currently loaded df_scores (already computed)
        pop_means, pop_stds = means, stds
        # align indices
        pop_means = pop_means.reindex(FEATURE_COLS).fillna(0.0)
        pop_stds = pop_stds.reindex(FEATURE_COLS).replace(0.0, 1.0).fillna(1.0)
        z = (newdf[FEATURE_COLS] - pop_means) / pop_stds
        # simple score: sum of abs z across features (you can weight features later)
        demo_scores = z.abs().sum(axis=1).values

    # attach scores to newdf and show top k
    newdf["demo_score"] = demo_scores
    newdf_sorted = newdf.sort_values("demo_score", ascending=False).reset_index(drop=True)
    top_preview_k = min(50, len(newdf_sorted))
    st.write(f"Top {top_preview_k} rows by demo score:")
    # show user/day if present
    display_cols = (["user","day"] if ("user" in newdf.columns and "day" in newdf.columns) else []) + FEATURE_COLS + ["demo_score"]
    st.dataframe(newdf_sorted[display_cols].head(top_preview_k), width='stretch', height=360)

    # allow download of scored file
    out = "plots/uploaded_scored.csv"
    newdf_sorted.to_csv(out, index=False)
    with open(out, "rb") as f:
        st.download_button("Download scored CSV", data=f, file_name="uploaded_scored.csv")

    # brief explanation for presentation
    st.markdown("**What you are seeing:**")
    st.write("- `demo_score` is a quick composite score indicating how far this row's features deviate from the population average.")
    st.write("- Higher `demo_score` means more unusual. In the presentation, explain that the demo shows the pipeline is able to score unseen rows and rank them for investigation.")


#!/usr/bin/env python3
"""
Robust grouped CV for Isolation Forest, stratified by day.
- Creates StratifiedKFold on days (day label = 1 if any attack on that day).
- Maps day folds to rows and trains IF on training-day rows.
- Evaluates AP on validation-day rows.
- Saves final model + scaler into models/cv_group_if/
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
import joblib
from datetime import datetime

# ---------- CONFIG ----------
N_SPLITS = 5            # will be adjusted automatically if #attack_days < N_SPLITS
RANDOM_STATE = 42
N_ESTIMATORS = 256
N_JOBS = -1
MODEL_DIR = "models/cv_group_if"
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------- LOAD DATA ----------
print("Loading features from:", "data/features_user_day_full.parquet")
df = pd.read_parquet("data/features_user_day_full.parquet")
print("Shape:", df.shape)

# ensure is_attack label present (0/1)
if 'is_attack' not in df.columns:
    print("Warning: 'is_attack' column not found in merged features. Creating from redteam if available.")
    if os.path.exists("data/redteam_user_day.parquet"):
        rt = pd.read_parquet("data/redteam_user_day.parquet")
        rt['is_attack'] = 1
        # merge label on user+day
        lab = rt[['user','day','is_attack']]
        df = df.merge(lab, on=['user','day'], how='left')
        df['is_attack'] = df['is_attack'].fillna(0).astype(int)
    else:
        df['is_attack'] = 0

# list of feature columns to use for IF (numeric only)
# adjust this list to match your dataset columns; we try to pick sensible defaults.
feature_cols = [
    'total_logins','succ_logins','fail_logins','unique_src_computers',
    'avg_login_hour','night_logins','success_ratio',
    'proc_start_count','unique_procs','flows_out_count','bytes_sum','dns_count','unique_dns'
]
# keep only feature columns that actually exist
feature_cols = [c for c in feature_cols if c in df.columns]
print("Using feature columns:", feature_cols)

# ---------- Prepare stratify-by-day folds ----------
# aggregate label by day: day_label = 1 if any row that day has is_attack==1
day_labels = df.groupby('day')['is_attack'].max().reset_index().rename(columns={'is_attack':'day_has_attack'})
days = day_labels['day'].values
labels = day_labels['day_has_attack'].values.astype(int)
n_attack_days = int(labels.sum())
print("Total unique days:", len(days), " Attack days:", n_attack_days)

# adjust n_splits if needed
n_splits = N_SPLITS
if n_attack_days < n_splits:
    n_splits = max(2, n_attack_days) if n_attack_days > 0 else 2
    print(f"Adjusting n_splits to {n_splits} because attack_days={n_attack_days}")

skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

aps = []
fold_no = 0

# We'll save a scaler trained on training folds (fit on all data at end too)
global_scaler = StandardScaler()

print("Starting stratified-by-day CV with", n_splits, "folds...")

for train_day_idx, val_day_idx in skf.split(days, labels):
    fold_no += 1
    train_days = set(days[train_day_idx])
    val_days = set(days[val_day_idx])

    train_mask = df['day'].isin(train_days)
    val_mask = df['day'].isin(val_days)

    X_train = df.loc[train_mask, feature_cols].fillna(0).values
    X_val = df.loc[val_mask, feature_cols].fillna(0).values
    y_val = df.loc[val_mask, 'is_attack'].astype(int).values

    print(f"Fold {fold_no}: val size={len(y_val)}, pos={int(y_val.sum())}", end=", ")

    if len(X_train) == 0 or len(X_val) == 0:
        print("skipping fold due to empty train/val")
        aps.append(np.nan)
        continue

    # standardize (fit scaler on train fold)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    # train IF on train fold
    clf = IsolationForest(
        n_estimators=N_ESTIMATORS,
        max_samples='auto',
        contamination='auto',
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS
    )
    clf.fit(X_train_s)

    # score validation
    scores_val = -clf.decision_function(X_val_s)  # higher = more anomalous
    if int(y_val.sum()) == 0:
        ap = np.nan
    else:
        ap = average_precision_score(y_val, scores_val)
    print(f"AP={ap}")
    aps.append(ap)

mean_ap = float(np.nanmean(aps))
print("Mean AP across folds:", mean_ap)

# ---------- Train final IF on all data and save ----------
print("Training final IsolationForest on ALL data...")
X_all = df[feature_cols].fillna(0).values
final_scaler = StandardScaler()
X_all_s = final_scaler.fit_transform(X_all)
final_if = IsolationForest(
    n_estimators=N_ESTIMATORS,
    max_samples='auto',
    contamination='auto',
    random_state=RANDOM_STATE,
    n_jobs=N_JOBS
)
final_if.fit(X_all_s)

# save model and scaler
joblib.dump(final_if, os.path.join(MODEL_DIR, "if_group_final.joblib"))
joblib.dump(final_scaler, os.path.join(MODEL_DIR, "scaler_group_final.joblib"))

# save meta
meta = {
    "created_at": datetime.utcnow().isoformat(),
    "n_splits": n_splits,
    "mean_ap": mean_ap,
    "n_attack_days": int(n_attack_days),
    "feature_cols": feature_cols
}
with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

print("Trained final IF on all data and saved to", MODEL_DIR)
print("Meta:", meta)

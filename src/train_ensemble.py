# src/train_ensemble.py
import os, json, joblib, time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
import torch, torch.nn as nn

FEAT_PATH = "data/features_user_day_full.parquet"
RED_PATH = "data/redteam_user_day.parquet"
IF_DIR = "models/cv_if"
AE_DIR = "models/cv_ae"
OUT_DIR = "models/ensemble"
OUT_SCORES = "data/anomaly_scores_ensemble.parquet"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs("plots", exist_ok=True)

# helper AE class same as training
class AE(nn.Module):
    def __init__(self, n_in, latent=8):
        super().__init__()
        hidden = max(32, n_in*2)
        self.enc = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, latent))
        self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, n_in))
    def forward(self, x):
        return self.dec(self.enc(x))

# load features
df = pd.read_parquet(FEAT_PATH)
feature_cols = [c for c in df.columns if c not in ['user','day','is_attack']]

X = df[feature_cols].fillna(0).values

# IF
if_model_path = os.path.join(IF_DIR, "if_final.joblib")
if_scaler_path = os.path.join(IF_DIR, "scaler_if_final.joblib")
if os.path.exists(if_model_path) and os.path.exists(if_scaler_path):
    clf_if = joblib.load(if_model_path)
    scaler_if = joblib.load(if_scaler_path)
    X_if = scaler_if.transform(X)
    if_scores = -clf_if.decision_function(X_if)
    print("Computed IF scores.")
else:
    print("IF model or scaler not found in", IF_DIR)
    if_scores = np.zeros(X.shape[0])

# AE
ae_model_path = os.path.join(AE_DIR, "ae_final.pth")
ae_scaler_path = os.path.join(AE_DIR, "scaler_ae_final.joblib")
ae_recon_path = "data/ae_recon_error_user_day.parquet"
if os.path.exists(ae_model_path) and os.path.exists(ae_scaler_path):
    scaler_ae = joblib.load(ae_scaler_path)
    X_ae = scaler_ae.transform(X)
    # load model and compute recon errors if ae_recon_path missing
    n_in = X_ae.shape[1]
    ae = AE(n_in, latent=8)
    device = torch.device("cpu")
    ae.load_state_dict(torch.load(ae_model_path, map_location=device))
    ae.to(device)
    ae.eval()
    with torch.no_grad():
        Xt = torch.from_numpy(X_ae.astype("float32")).to(device)
        recon = ae(Xt).cpu().numpy()
    ae_errs = ((recon - X_ae) ** 2).mean(axis=1)
    print("Computed AE reconstruction errors.")
else:
    print("AE model or scaler not found in", AE_DIR)
    ae_errs = np.zeros(X.shape[0])

# Normalize scores
def zscore(a):
    a = np.asarray(a, dtype=float)
    mean = np.nanmean(a); std = np.nanstd(a)
    if std == 0:
        return np.zeros_like(a)
    return (a - mean) / (std + 1e-12)

if_z = zscore(if_scores); ae_z = zscore(ae_errs)

# labels if available
y = None
if os.path.exists(RED_PATH):
    red = pd.read_parquet(RED_PATH)
    df = df.merge(red, on=['user','day'], how='left')
    df['is_attack'] = df['is_attack'].fillna(0).astype(int)
    y = df['is_attack'].values
else:
    print("No redteam_user_day.parquet found; alpha selection will be 0.5 by default.")

alphas = np.linspace(0.0, 1.0, 21)
best = {"alpha": 0.5, "mean_ap": -1}
for a in alphas:
    comb = a * if_z + (1.0 - a) * ae_z
    if y is None or y.sum() == 0:
        mean_ap = np.nan
    else:
        mean_ap = average_precision_score(y, comb)
    if y is not None and not np.isnan(mean_ap) and mean_ap > best["mean_ap"]:
        best = {"alpha": float(a), "mean_ap": float(mean_ap)}

if best["mean_ap"] < 0:
    best = {"alpha": 0.5, "mean_ap": None}

print("Selected alpha:", best["alpha"], "mean_ap:", best["mean_ap"])

# compute ensemble score
ensemble_score = best["alpha"] * if_z + (1.0 - best["alpha"]) * ae_z
out_df = df.copy()
out_df['if_score'] = if_scores
out_df['ae_err'] = ae_errs
out_df['if_z'] = if_z
out_df['ae_z'] = ae_z
out_df['ensemble_score'] = ensemble_score
contamination = 0.01
n_top = max(1, int(contamination * len(ensemble_score)))
top_idx = np.argsort(-ensemble_score)[:n_top]
out_df['is_anomaly_ensemble'] = 0
out_df.loc[top_idx, 'is_anomaly_ensemble'] = 1

# attach per-feature AE recon errors if available
if os.path.exists(ae_recon_path):
    ae_recon = pd.read_parquet(ae_recon_path)
    # merge on user/day
    out_df = out_df.merge(ae_recon, on=['user','day'], how='left')
else:
    # create zero columns named recon_<feature>
    for c in feature_cols:
        out_df[f'recon_{c}'] = 0.0

out_df.to_parquet(OUT_SCORES, index=False)
manifest = {
    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "if_model": if_model_path if os.path.exists(if_model_path) else None,
    "ae_model": ae_model_path if os.path.exists(ae_model_path) else None,
    "alpha": best["alpha"],
    "alpha_mean_ap": best["mean_ap"],
    "n_rows": int(len(out_df)),
    "feature_cols": feature_cols
}
with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)

print("Saved ensemble scores to", OUT_SCORES)
print("Saved manifest to", os.path.join(OUT_DIR, "manifest.json"))

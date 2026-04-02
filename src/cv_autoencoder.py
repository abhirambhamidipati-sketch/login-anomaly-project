# src/cv_autoencoder.py
"""
CV for Autoencoder + save per-feature reconstruction errors for final model.
Saves:
 - models/cv_ae/ae_final.pth
 - models/cv_ae/scaler_ae_final.joblib
 - data/ae_recon_error_user_day.parquet (columns: user, day, recon_<feature1>, recon_<feature2>, ...)
"""
import os, numpy as np, pandas as pd, joblib, time
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

FEAT = 'data/features_user_day_full.parquet'
RED = 'data/redteam_user_day.parquet'
OUT = 'models/cv_ae'
os.makedirs(OUT, exist_ok=True)
os.makedirs('data', exist_ok=True)

# --- load data
df = pd.read_parquet(FEAT)
if os.path.exists(RED):
    df_red = pd.read_parquet(RED)
    df = df.merge(df_red, on=['user','day'], how='left')
    df['is_attack'] = df['is_attack'].fillna(0).astype(int)
else:
    df['is_attack'] = 0

feature_cols = [c for c in df.columns if c not in ['user','day','is_attack']]
print('Using features:', feature_cols)

X_all = df[feature_cols].fillna(0).values
y_all = df['is_attack'].values
groups = df['user'].values

# --- simple autoencoder
class AE(nn.Module):
    def __init__(self, n_in, latent=8):
        super().__init__()
        hidden = max(32, n_in*2)
        self.enc = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, latent))
        self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, n_in))
    def forward(self, x):
        return self.dec(self.enc(x))

def train_epoch(model, loader, optim, loss_fn, device):
    model.train()
    total_loss = 0.0
    for xb in loader:
        xb = xb[0].to(device)
        optim.zero_grad()
        recon = model(xb)
        loss = loss_fn(recon, xb)
        loss.backward()
        optim.step()
        total_loss += float(loss.item()) * xb.size(0)
    return total_loss / len(loader.dataset)

def get_recon_errors_per_feature(model, X, device):
    model.eval()
    with torch.no_grad():
        X_t = torch.from_numpy(X.astype('float32')).to(device)
        recon = model(X_t).cpu().numpy()
    # per-feature MSE (vector)
    per_feature_err = (recon - X)**2  # shape (n_rows, n_features)
    # also compute row-wise mean error
    row_err = per_feature_err.mean(axis=1)
    return row_err, per_feature_err

# --- CV settings
n_splits = min(3, max(2, len(np.unique(groups))))
gkf = GroupKFold(n_splits=n_splits)
fold = 0
aps = []
device = 'cpu'  # change to 'cuda' if you have GPU configured

for train_idx, val_idx in gkf.split(X_all, y_all, groups):
    fold += 1
    Xtr, Xv = X_all[train_idx], X_all[val_idx]
    yv = y_all[val_idx]
    if Xtr.shape[0] < 2 or Xv.shape[0] < 1:
        print(f'Fold {fold}: not enough data, skipping')
        aps.append(np.nan)
        continue

    # scale
    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    Xv_s = scaler.transform(Xv)

    # model
    n_in = Xtr_s.shape[1]
    model = AE(n_in, latent=8).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr_s.astype('float32'))), batch_size=32, shuffle=True)

    # train
    epochs = 25
    for epoch in range(epochs):
        _ = train_epoch(model, loader, optim, loss_fn, device)

    # recon errors on val
    errs_row, _ = get_recon_errors_per_feature(model, Xv_s, device)
    if yv.sum() == 0:
        ap = float('nan')
    else:
        ap = average_precision_score(yv, errs_row)
    aps.append(ap)
    print(f'Fold {fold}: val_size={len(val_idx)}, pos={int(yv.sum())}, AP={ap}')

# summary
mean_ap = np.nanmean(aps)
print('Mean AP across folds:', mean_ap)

# Train final AE on ALL data and save per-feature errors
scaler_all = StandardScaler().fit(X_all)
X_all_s = scaler_all.transform(X_all)
n_in = X_all_s.shape[1]
final_model = AE(n_in, latent=8).to(device)
optim = torch.optim.Adam(final_model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()
loader_all = DataLoader(TensorDataset(torch.from_numpy(X_all_s.astype('float32'))), batch_size=64, shuffle=True)
for epoch in range(30):
    _ = train_epoch(final_model, loader_all, optim, loss_fn, device)

# compute per-feature recon errors on all rows
row_errs, per_feat_errs = get_recon_errors_per_feature(final_model, X_all_s, device)
# save per-feature errors into parquet with user/day keys
cols = ['user','day'] + [f'recon_{c}' for c in feature_cols]
df_err = pd.DataFrame(columns=cols)
df_err['user'] = df['user'].values
df_err['day'] = df['day'].values
# per_feat_errs currently on scaled space; it's fine for relative ranking
for i, c in enumerate(feature_cols):
    df_err[f'recon_{c}'] = per_feat_errs[:, i].astype(float)
out_path = 'data/ae_recon_error_user_day.parquet'
df_err.to_parquet(out_path, index=False)

# save model & scaler
torch.save(final_model.state_dict(), os.path.join(OUT, 'ae_final.pth'))
joblib.dump(scaler_all, os.path.join(OUT, 'scaler_ae_final.joblib'))

print('Saved AE model and scaler to', OUT)
print('Saved per-feature AE recon errors to', out_path)

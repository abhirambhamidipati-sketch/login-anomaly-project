# src/ae_sweep.py
import argparse, pathlib, json, time
from sklearn.preprocessing import StandardScaler
import torch, torch.nn as nn, torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from tqdm import tqdm
import joblib

# minimal AE for tabular numeric features
class AE(nn.Module):
    def __init__(self, input_dim, latent):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(input_dim, max(8, latent*2)), nn.ReLU(), nn.Linear(max(8, latent*2), latent))
        self.dec = nn.Sequential(nn.Linear(latent, max(8, latent*2)), nn.ReLU(), nn.Linear(max(8, latent*2), input_dim))
    def forward(self, x): return self.dec(self.enc(x))

def train_one(Xtrain, Xval, latent=8, lr=1e-3, epochs=30, batch=128, device='cpu'):
    scaler = StandardScaler()
    Xtrain_s = scaler.fit_transform(Xtrain)
    Xval_s = scaler.transform(Xval)
    tr = torch.tensor(Xtrain_s, dtype=torch.float32).to(device)
    va = torch.tensor(Xval_s, dtype=torch.float32).to(device)
    model = AE(Xtrain.shape[1], latent).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(tr.size(0))
        for i in range(0, tr.size(0), batch):
            batch_idx = perm[i:i+batch]
            xb = tr[batch_idx]
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward()
            opt.step()
    # compute val recon error
    model.eval()
    with torch.no_grad():
        rec = model(va)
        err = ((rec - va)**2).mean().item()
    return model, scaler, err

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="data/features_user_day_full.parquet")
    parser.add_argument("--out", default="models/ae_sweep")
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.features)
    # select numeric features only (drop user/day)
    df_num = df.select_dtypes(include=[np.number]).fillna(0)
    X = df_num.values
    kf = KFold(n_splits=3, shuffle=True, random_state=0)
    config_grid = [{"latent":l, "lr":lr, "epochs":ep} for l in [4,8,16] for lr in [1e-3,5e-4] for ep in [20]]
    results = []
    for cfg in config_grid:
        errs = []
        for train_idx, val_idx in kf.split(X):
            Xtrain, Xval = X[train_idx], X[val_idx]
            model, scaler, err = train_one(Xtrain, Xval, latent=cfg["latent"], lr=cfg["lr"], epochs=cfg["epochs"])
            errs.append(err)
        mean_err = float(np.mean(errs))
        cfg_out = dict(cfg); cfg_out["mean_val_err"]=mean_err
        results.append(cfg_out)
        print("cfg", cfg_out)
    best = min(results, key=lambda x: x["mean_val_err"])
    (out/"results.json").write_text(json.dumps(results, indent=2))
    (out/"best.json").write_text(json.dumps(best, indent=2))
    print("Best:", best)

if __name__ == "__main__":
    main()

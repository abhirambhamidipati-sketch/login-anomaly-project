# src/cv_iforest.py
import os, numpy as np, pandas as pd, joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from itertools import product

FEAT_PATH = 'data/features_user_day_full.parquet'
RED_PATH = 'data/redteam_user_day.parquet'  # will be created from redteam.txt.gz if missing
OUT_DIR = 'models/cv_if'
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_parquet(FEAT_PATH)

# create redteam_user_day.parquet from data/redteam.txt.gz if not present
if not os.path.exists(RED_PATH):
    import gzip
    rows=[]
    if os.path.exists('data/redteam.txt.gz'):
        with gzip.open('data/redteam.txt.gz','rt', errors='ignore') as f:
            for line in f:
                parts=line.strip().split(',')
                if len(parts) < 4: continue
                t = int(parts[0]); user = parts[1]; day = t // 86400
                rows.append({'user':user,'day':day,'is_attack':1})
    if rows:
        pd.DataFrame(rows).to_parquet(RED_PATH, index=False)
        print('Created', RED_PATH)

if os.path.exists(RED_PATH):
    df_red = pd.read_parquet(RED_PATH)
    df = df.merge(df_red, on=['user','day'], how='left')
    df['is_attack'] = df['is_attack'].fillna(0).astype(int)
else:
    df['is_attack'] = 0

days = sorted(df['day'].unique())
if len(days) < 2:
    print('Not enough days for time-based CV; exiting.')
    exit(0)
n_splits = min(3, max(1, len(days)-1))
chunks = np.array_split(days, n_splits+1)

feature_cols = [c for c in df.columns if c not in ['user','day','is_attack']]
print('Feature cols used:', feature_cols)

param_grid = {
    'n_estimators':[100,200],
    'max_samples':['auto',0.5],
    'contamination':[0.01, 0.05]
}
grid = list(product(*(param_grid[k] for k in param_grid)))
grid_keys = list(param_grid.keys())
results=[]

for combo in grid:
    params = dict(zip(grid_keys, combo))
    aps=[]
    for i in range(1, n_splits+1):
        train_days = np.concatenate(chunks[:i])
        val_days = chunks[i]
        train_idx = df['day'].isin(train_days)
        val_idx = df['day'].isin(val_days)
        Xtr = df.loc[train_idx, feature_cols].fillna(0).values
        Xv = df.loc[val_idx, feature_cols].fillna(0).values
        yv = df.loc[val_idx, 'is_attack'].values
        if Xtr.shape[0] < 5 or Xv.shape[0] < 1:
            aps.append(np.nan); continue
        scaler = StandardScaler().fit(Xtr)
        Xtr_s = scaler.transform(Xtr)
        Xv_s = scaler.transform(Xv)
        clf = IsolationForest(random_state=42, **params, n_jobs=-1)
        clf.fit(Xtr_s)
        scores = -clf.decision_function(Xv_s)
        if yv.sum() == 0:
            aps.append(np.nan)
        else:
            aps.append(average_precision_score(yv, scores))
    results.append({'params':params, 'aps':aps, 'mean_ap':np.nanmean(aps)})
results_sorted = sorted(results, key=lambda x: np.nan_to_num(x['mean_ap']), reverse=True)
best = results_sorted[0]
print('Best params:', best['params'], 'mean_ap=', best['mean_ap'])
# Train final on all data with best params
scaler_all = StandardScaler().fit(df[feature_cols].fillna(0).values)
Xall = scaler_all.transform(df[feature_cols].fillna(0).values)
clf_final = IsolationForest(random_state=42, **best['params'], n_jobs=-1)
clf_final.fit(Xall)
joblib.dump(clf_final, os.path.join(OUT_DIR,'if_final.joblib'))
joblib.dump(scaler_all, os.path.join(OUT_DIR,'scaler_if_final.joblib'))
print('Saved final model and scaler to', OUT_DIR)

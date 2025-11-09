# src/cv_group_iforest.py
import os, numpy as np, pandas as pd, joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

FEAT = 'data/features_user_day_full.parquet'
RED = 'data/redteam_user_day.parquet'
OUT = 'models/cv_group_if'
os.makedirs(OUT, exist_ok=True)

df = pd.read_parquet(FEAT)
if os.path.exists(RED):
    red = pd.read_parquet(RED)
    df = df.merge(red, on=['user','day'], how='left')
    df['is_attack'] = df['is_attack'].fillna(0).astype(int)
else:
    df['is_attack'] = 0

feature_cols = [c for c in df.columns if c not in ['user','day','is_attack']]
X = df[feature_cols].fillna(0).values
y = df['is_attack'].values
groups = df['user'].values

gkf = GroupKFold(n_splits=min(3, len(np.unique(groups))))
aps = []
fold = 0
for train_idx, val_idx in gkf.split(X, y, groups):
    fold += 1
    Xtr, Xv = X[train_idx], X[val_idx]
    yv = y[val_idx]
    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    Xv_s = scaler.transform(Xv)
    clf = IsolationForest(n_estimators=200, contamination=0.05, random_state=42, n_jobs=-1)
    clf.fit(Xtr_s)
    scores = -clf.decision_function(Xv_s)
    if yv.sum() == 0:
        ap = float('nan')
    else:
        ap = average_precision_score(yv, scores)
    aps.append(ap)
    print(f'Fold {fold}: val size={len(val_idx)}, pos={int(yv.sum())}, AP={ap}')

mean_ap = np.nanmean(aps)
print('Mean AP across folds:', mean_ap)

# Train final on all data and save
scaler_all = StandardScaler().fit(X)
Xall = scaler_all.transform(X)
clf_final = IsolationForest(n_estimators=200, contamination=0.05, random_state=42, n_jobs=-1)
clf_final.fit(Xall)
joblib.dump(clf_final, os.path.join(OUT,'if_group_final.joblib'))
joblib.dump(scaler_all, os.path.join(OUT,'scaler_group_final.joblib'))
print('Trained final IF on all data and saved to', OUT)

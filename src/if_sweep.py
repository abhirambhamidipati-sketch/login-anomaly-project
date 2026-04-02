# src/if_sweep.py
import argparse, joblib, json, pathlib
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="data/features_user_day_full.parquet")
    parser.add_argument("--out", default="models/if_sweep")
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.features)
    # use numeric features
    X = df.select_dtypes(include=[np.number]).fillna(0).values
    # use redteam labels if available for simple scoring
    y = df['is_attack'].values if 'is_attack' in df.columns else np.zeros(X.shape[0])
    grid = []
    for n in [100,200]:
        for cont in [0.001, 0.005, 0.01]:
            clf = IsolationForest(n_estimators=n, contamination=cont, random_state=0)
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X)
            clf.fit(Xs)
            scores = -clf.decision_function(Xs)
            ap = average_precision_score(y, scores) if y.sum()>0 else None
            grid.append({"n":n,"cont":cont,"ap":ap})
            print("n",n,"cont",cont,"ap",ap)
    (out/"if_grid.json").write_text(json.dumps(grid, indent=2))

if __name__ == "__main__":
    main()

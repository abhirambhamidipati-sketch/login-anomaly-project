# src/preview_ensemble.py
import pandas as pd
p = 'data/anomaly_scores_ensemble.parquet'
df = pd.read_parquet(p)
print('rows,cols:', df.shape)
print('Top anomalies by ensemble_score:')
print(df.sort_values('ensemble_score', ascending=False).head(10).to_string(index=False))

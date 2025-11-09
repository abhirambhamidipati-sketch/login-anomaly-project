# src/train_model.py
# Train Isolation Forest on LANL user-day features
import os
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import numpy as np

IN_PATH = os.path.join('data', 'features_user_day.parquet')
OUT_PATH = os.path.join('data', 'anomaly_scores.parquet')

print('Loading features from:', IN_PATH)
df = pd.read_parquet(IN_PATH)
print('Shape:', df.shape)

# Select numeric columns for training (exclude identifiers)
feature_cols = ['total_logins', 'succ_logins', 'fail_logins',
                'unique_src_computers', 'avg_login_hour',
                'night_logins', 'success_ratio']

X = df[feature_cols].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print('Training Isolation Forest...')
model = IsolationForest(
    n_estimators=200,
    contamination=0.1,  # roughly 10% of data flagged as anomalies (adjustable)
    random_state=42,
    n_jobs=-1
)
model.fit(X_scaled)

# Anomaly scores (lower = more anomalous)
scores = model.decision_function(X_scaled)
labels = model.predict(X_scaled)  # -1 = anomaly, 1 = normal

df['anomaly_score'] = scores
df['is_anomaly'] = (labels == -1).astype(int)

# Sort by anomaly score ascending (most anomalous first)
df_sorted = df.sort_values(by='anomaly_score', ascending=True)

# Save results
df_sorted.to_parquet(OUT_PATH, index=False)
print('Saved anomaly scores to', OUT_PATH)
print('Top anomalies:')
print(df_sorted[['user','day','anomaly_score','is_anomaly']].head(10).to_string(index=False))

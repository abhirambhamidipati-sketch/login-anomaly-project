# src/eda_analysis.py
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

IN_PATH = os.path.join('data','features_user_day.parquet')
OUT_DIR = os.path.join('plots')
os.makedirs(OUT_DIR, exist_ok=True)

print('Loading features from:', IN_PATH)
df = pd.read_parquet(IN_PATH)
print('Shape:', df.shape)
print('\nColumns:', list(df.columns))
print('\nSummary statistics:\n', df.describe())

# Plot distributions for numeric features
num_cols = [c for c in df.columns if c not in ['user','day']]
for col in num_cols:
    plt.figure(figsize=(6,4))
    sns.histplot(df[col], bins=10, kde=True)
    plt.title(f'Distribution of {col}')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f'dist_{col}.png'))
    plt.close()

# Correlation heatmap
plt.figure(figsize=(8,6))
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'correlation_heatmap.png'))
plt.close()

print('\nEDA plots saved to', OUT_DIR)

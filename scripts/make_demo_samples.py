import os, sys
import pandas as pd

P = 'data/features_user_day_full.parquet'
if not os.path.exists(P):
    print('ERROR: parquet not found:', P)
    sys.exit(1)

print('Reading:', P)
df = pd.read_parquet(P)

# quick sanitization: ensure feature cols exist (if not, fail)
FEATURE_COLS = [
    "total_logins","succ_logins","fail_logins","unique_src_computers",
    "avg_login_hour","night_logins","success_ratio",
    "proc_start_count","unique_procs","flows_out_count","bytes_sum","dns_count","unique_dns"
]
missing = [c for c in FEATURE_COLS if c not in df.columns]
if missing:
    print('ERROR: missing required feature columns:', missing)
    sys.exit(1)

# shuffle once so samples are different
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

samples = [
    (50, 'data/SAMPLE1.csv'),
    (100, 'data/SAMPLE2.csv'),
    (200, 'data/SAMPLE3.csv')
]

for n, out_path in samples:
    n = min(n, len(df))
    sample_df = df.sample(n=n, random_state=n).reset_index(drop=True)
    sample_df.to_csv(out_path, index=False)
    print(f'Saved {out_path} — rows={len(sample_df)}')
print('All done.')

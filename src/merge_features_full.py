# src/merge_features_full.py
# Merge auth user-day features with proc/flows/dns aggregates using simple mapping
import pandas as pd, os, gzip

auth_path = 'data/features_user_day.parquet'
proc_path = 'data/proc_user_day.parquet'
flows_path = 'data/flows_computer_day.parquet'
dns_path = 'data/dns_computer_day.parquet'
out_path = 'data/features_user_day_full.parquet'

if not os.path.exists(auth_path):
    raise SystemExit('Missing auth features: run src/feature_engineering.py first')

df_auth = pd.read_parquet(auth_path)

# merge proc (user-day)
if os.path.exists(proc_path):
    df_proc = pd.read_parquet(proc_path)
    df = df_auth.merge(df_proc, on=['user','day'], how='left')
else:
    df = df_auth.copy()

# fill proc features
df['proc_start_count'] = df.get('proc_start_count', 0).fillna(0)
df['unique_procs'] = df.get('unique_procs', 0).fillna(0)

# Build user-day -> computer mapping from auth logs (first seen computer)
user_comp = {}
if os.path.exists('data/auth.txt.gz'):
    with gzip.open('data/auth.txt.gz','rt', errors='ignore') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 5: continue
            t = int(parts[0]); src_user = parts[1]; src_comp = parts[3]
            day = t // 86400
            key = (src_user, day)
            if key not in user_comp:
                user_comp[key] = src_comp

# attach flows features per user-day by mapping computer -> user
if os.path.exists(flows_path):
    df_flows = pd.read_parquet(flows_path)
    flows_merged = []
    for idx, row in df.iterrows():
        key = (row['user'], int(row['day']))
        comp = user_comp.get(key, None)
        if comp is None:
            flows_merged.append({'flows_out_count':0,'bytes_sum':0})
        else:
            rec = df_flows[(df_flows['computer']==comp) & (df_flows['day']==row['day'])]
            if rec.shape[0]==0:
                flows_merged.append({'flows_out_count':0,'bytes_sum':0})
            else:
                r = rec.iloc[0]
                flows_merged.append({'flows_out_count':int(r['flows_out_count']),'bytes_sum':int(r['bytes_sum'])})
    flows_df = pd.DataFrame(flows_merged)
    df = pd.concat([df.reset_index(drop=True), flows_df.reset_index(drop=True)], axis=1)
else:
    df['flows_out_count'] = 0
    df['bytes_sum'] = 0

# attach dns features similarly
if os.path.exists(dns_path):
    df_dns = pd.read_parquet(dns_path)
    dns_merged = []
    for idx, row in df.iterrows():
        key = (row['user'], int(row['day']))
        comp = user_comp.get(key, None)
        if comp is None:
            dns_merged.append({'dns_count':0,'unique_dns':0})
        else:
            rec = df_dns[(df_dns['computer']==comp) & (df_dns['day']==row['day'])]
            if rec.shape[0]==0:
                dns_merged.append({'dns_count':0,'unique_dns':0})
            else:
                r = rec.iloc[0]
                dns_merged.append({'dns_count':int(r['dns_count']),'unique_dns':int(r['unique_dns'])})
    dns_df = pd.DataFrame(dns_merged)
    df = pd.concat([df.reset_index(drop=True), dns_df.reset_index(drop=True)], axis=1)
else:
    df['dns_count'] = 0
    df['unique_dns'] = 0

df.fillna(0, inplace=True)
df.to_parquet(out_path, index=False)
print('Saved merged features to', out_path, 'shape=', df.shape)

# src/feature_engineering.py
# Streaming feature extraction for LANL auth.txt.gz -> per user-day features
import gzip, os, sys
from collections import defaultdict
import pandas as pd
from datetime import datetime

IN_PATH = os.path.join('data','auth.txt.gz')   # will also work for mock small file
OUT_PATH = os.path.join('data','features_user_day.parquet')

if not os.path.exists(IN_PATH):
    print('Input file not found:', IN_PATH)
    sys.exit(1)

# We'll store aggregates in dictionaries keyed by (user, day)
# day = time_seconds // 86400 (LANL epoch)
counts = defaultdict(int)
succ = defaultdict(int)
fail = defaultdict(int)
src_comps = defaultdict(set)
sum_seconds_in_day = defaultdict(int)
count_seconds = defaultdict(int)
night_counts = defaultdict(int)

def parse_line(line):
    # Each line: time,source user@domain,destination user@domain,source computer,destination computer,auth_type,logon_type,orientation,result
    parts = line.strip().split(',')
    if len(parts) < 9:
        return None
    try:
        t = int(parts[0])
    except:
        return None
    src_user = parts[1]
    # dest_user = parts[2]  # not used for now
    src_comp = parts[3]
    # dst_comp = parts[4]
    result = parts[8]
    return t, src_user, src_comp, result

# Read streaming
print('Streaming read from', IN_PATH)
with gzip.open(IN_PATH, 'rt', errors='ignore') as f:
    for i, line in enumerate(f):
        parsed = parse_line(line)
        if parsed is None:
            continue
        t, user, src_comp, result = parsed
        day = t // 86400  # integer day index (LANL uses epoch start=1)
        key = (user, day)
        counts[key] += 1
        if result.lower().startswith('s'):   # 'Success' -> succ
            succ[key] += 1
        else:
            fail[key] += 1
        src_comps[key].add(src_comp)
        sec_in_day = t % 86400
        sum_seconds_in_day[key] += sec_in_day
        count_seconds[key] += 1
        hour = sec_in_day // 3600
        if hour < 6 or hour >= 23:
            night_counts[key] += 1
        # optional: print progress
        if (i+1) % 500000 == 0:
            print(f'Processed {i+1} lines...')

# Convert to DataFrame
rows = []
for (user, day) in counts.keys():
    total = counts[(user,day)]
    s = succ[(user,day)]
    f = fail[(user,day)]
    unique_src = len(src_comps[(user,day)])
    avg_sec = sum_seconds_in_day[(user,day)] / max(1, count_seconds[(user,day)])
    avg_hour = int(avg_sec // 3600)
    night = night_counts[(user,day)]
    rows.append({
        'user': user,
        'day': int(day),
        'total_logins': int(total),
        'succ_logins': int(s),
        'fail_logins': int(f),
        'unique_src_computers': int(unique_src),
        'avg_login_hour': int(avg_hour),
        'night_logins': int(night)
    })

df = pd.DataFrame(rows)
if df.shape[0] == 0:
    print('No rows extracted - check input file format.')
    sys.exit(1)

# additional derived features
df['success_ratio'] = df['succ_logins'] / (df['total_logins'] + 1e-9)

# Save parquet
df.to_parquet(OUT_PATH, index=False)
print('Saved features to', OUT_PATH)
print('Rows:', df.shape[0], 'Columns:', df.shape[1])
print(df.head(10).to_string(index=False))

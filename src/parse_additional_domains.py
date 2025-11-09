# src/parse_additional_domains.py
# parse mock proc/flows/dns into simple per-(entity,day) aggregates
import gzip, os, pandas as pd

os.makedirs('data', exist_ok=True)

# parse proc.txt.gz -> proc_user_day.parquet (user, day, proc_start_count, unique_procs)
proc_aggs = {}
if os.path.exists('data/proc.txt.gz'):
    with gzip.open('data/proc.txt.gz','rt', errors='ignore') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 5: continue
            t = int(parts[0]); user = parts[1]; proc = parts[3]; ev = parts[4]
            day = t // 86400
            key = (user, day)
            if key not in proc_aggs:
                proc_aggs[key] = {'proc_start_count':0, 'procs':set()}
            if ev.lower().startswith('start'):
                proc_aggs[key]['proc_start_count'] += 1
                proc_aggs[key]['procs'].add(proc)
rows = []
for (user,day),v in proc_aggs.items():
    rows.append({'user':user,'day':day,'proc_start_count':v['proc_start_count'],'unique_procs':len(v['procs'])})
pd.DataFrame(rows).to_parquet('data/proc_user_day.parquet', index=False)
print('Saved data/proc_user_day.parquet with', len(rows),'rows')

# parse flows.txt.gz -> flows_computer_day.parquet (computer, day, flows_out_count, bytes_sum)
flow_aggs = {}
if os.path.exists('data/flows.txt.gz'):
    with gzip.open('data/flows.txt.gz','rt', errors='ignore') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 9: continue
            t = int(parts[0]); src = parts[2]; b = int(parts[8])
            day = t // 86400
            key = (src, day)
            if key not in flow_aggs:
                flow_aggs[key] = {'flows_out_count':0, 'bytes_sum':0}
            flow_aggs[key]['flows_out_count'] += 1
            flow_aggs[key]['bytes_sum'] += b
rows = []
for (comp,day),v in flow_aggs.items():
    rows.append({'computer':comp,'day':day,'flows_out_count':v['flows_out_count'],'bytes_sum':v['bytes_sum']})
pd.DataFrame(rows).to_parquet('data/flows_computer_day.parquet', index=False)
print('Saved data/flows_computer_day.parquet with', len(rows),'rows')

# parse dns.txt.gz -> dns_computer_day.parquet (computer, day, dns_count, unique_dns)
dns_aggs = {}
if os.path.exists('data/dns.txt.gz'):
    with gzip.open('data/dns.txt.gz','rt', errors='ignore') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 3: continue
            t = int(parts[0]); src = parts[1]; resolved = parts[2]
            day = t // 86400
            key = (src, day)
            if key not in dns_aggs:
                dns_aggs[key] = {'dns_count':0, 'targets':set()}
            dns_aggs[key]['dns_count'] += 1
            dns_aggs[key]['targets'].add(resolved)
rows = []
for (comp,day),v in dns_aggs.items():
    rows.append({'computer':comp,'day':day,'dns_count':v['dns_count'],'unique_dns':len(v['targets'])})
pd.DataFrame(rows).to_parquet('data/dns_computer_day.parquet', index=False)
print('Saved data/dns_computer_day.parquet with', len(rows),'rows')

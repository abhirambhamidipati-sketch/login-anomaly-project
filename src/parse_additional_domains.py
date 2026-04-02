#!/usr/bin/env python3
# src/parse_additional_domains.py
"""
Memory-friendly LANL parsers for proc, flows, dns.
Streams gz files line-by-line and builds aggregates in dictionaries,
then dumps per-domain parquet files.
"""
import os
import gzip
import pandas as pd
from collections import defaultdict
import time
import gc

DATA_DIR = "data"
PRINT_EVERY = 1_000_000  # log progress every N lines

def safe_int(x):
    try:
        return int(x)
    except:
        return 0

def aggregate_proc():
    path = os.path.join(DATA_DIR, "proc.txt.gz")
    out_path = os.path.join(DATA_DIR, "proc_user_day.parquet")
    if not os.path.exists(path):
        print("⚠️ Missing:", path)
        return

    # Aggregation dicts
    # key: (user, day) -> proc_count, set(unique_proc_names)
    proc_count = defaultdict(int)
    unique_procs = defaultdict(set)

    start = time.time()
    n = 0
    with gzip.open(path, "rt", errors="ignore") as f:
        for line in f:
            n += 1
            parts = line.strip().split(',')
            # Expect: time,user@domain,computer,process,start/end  (but we only need some fields)
            if len(parts) < 4:
                continue
            t = parts[0]
            user = parts[1]
            # computer = parts[2]  # not used in these aggregates except if needed
            proc_name = parts[3] if len(parts) > 3 else "?"
            # compute day (LANL uses epoch seconds base 1, but relative day is fine)
            try:
                day = int(float(t)) // 86400
            except:
                day = 0

            key = (user, day)
            proc_count[key] += 1
            unique_procs[key].add(proc_name)

            if n % PRINT_EVERY == 0:
                elapsed = time.time()-start
                print(f"Read {n:,} lines... elapsed {elapsed:.0f}s, keys {len(proc_count):,}")

    # Build result rows
    rows = []
    for (user, day), cnt in proc_count.items():
        rows.append({
            "user": user,
            "day": day,
            "proc_start_count": cnt,
            "unique_procs": len(unique_procs[(user, day)])
        })

    # free memory used by sets/dicts not needed
    proc_count = None
    unique_procs = None
    gc.collect()

    df = pd.DataFrame(rows)
    df.sort_values(["user", "day"], inplace=True)
    df.to_parquet(out_path, index=False)
    print(f"✅ Saved {out_path} rows={len(df):,}")

def aggregate_flows():
    path = os.path.join(DATA_DIR, "flows.txt.gz")
    out_path = os.path.join(DATA_DIR, "flows_computer_day.parquet")
    if not os.path.exists(path):
        print("⚠️ Missing:", path)
        return

    # key: (computer, day) -> flows_out_count, bytes_sum
    flow_count = defaultdict(int)
    bytes_sum = defaultdict(int)

    start = time.time()
    n = 0
    with gzip.open(path, "rt", errors="ignore") as f:
        for line in f:
            n += 1
            parts = line.strip().split(',')
            # Expect: time,duration,source computer,source port,destination computer,destination port,protocol,packet count,byte count
            if len(parts) < 9:
                # try to be flexible: at least time, src, dst, bytes
                if len(parts) < 4:
                    continue
            t = parts[0]
            src = parts[2] if len(parts) > 2 else parts[1]
            # dest = parts[4] if len(parts) > 4 else None
            byte_field = parts[-1] if parts else "0"
            try:
                day = int(float(t)) // 86400
            except:
                day = 0
            key = (src, day)
            flow_count[key] += 1
            bytes_sum[key] += safe_int(byte_field)

            if n % PRINT_EVERY == 0:
                elapsed = time.time()-start
                print(f"Read {n:,} lines... elapsed {elapsed:.0f}s, keys {len(flow_count):,}")

    rows = []
    for (computer, day), cnt in flow_count.items():
        rows.append({
            "computer": computer,
            "day": day,
            "flows_out_count": cnt,
            "bytes_sum": bytes_sum[(computer, day)]
        })

    flow_count = None
    bytes_sum = None
    gc.collect()

    df = pd.DataFrame(rows)
    df.sort_values(["computer", "day"], inplace=True)
    df.to_parquet(out_path, index=False)
    print(f"✅ Saved {out_path} rows={len(df):,}")

def aggregate_dns():
    path = os.path.join(DATA_DIR, "dns.txt.gz")
    out_path = os.path.join(DATA_DIR, "dns_computer_day.parquet")
    if not os.path.exists(path):
        print("⚠️ Missing:", path)
        return

    # key: (computer, day) -> dns_count, set(unique_dns)
    dns_count = defaultdict(int)
    unique_dns = defaultdict(set)

    start = time.time()
    n = 0
    with gzip.open(path, "rt", errors="ignore") as f:
        for line in f:
            n += 1
            parts = line.strip().split(',')
            # Expect: time,source computer,computer resolved
            if len(parts) < 3:
                continue
            t = parts[0]
            comp = parts[1]
            dns_name = parts[2]
            try:
                day = int(float(t)) // 86400
            except:
                day = 0
            key = (comp, day)
            dns_count[key] += 1
            unique_dns[key].add(dns_name)

            if n % PRINT_EVERY == 0:
                elapsed = time.time()-start
                print(f"Read {n:,} lines... elapsed {elapsed:.0f}s, keys {len(dns_count):,}")

    rows = []
    for (computer, day), cnt in dns_count.items():
        rows.append({
            "computer": computer,
            "day": day,
            "dns_count": cnt,
            "unique_dns": len(unique_dns[(computer, day)])
        })

    dns_count = None
    unique_dns = None
    gc.collect()

    df = pd.DataFrame(rows)
    df.sort_values(["computer", "day"], inplace=True)
    df.to_parquet(out_path, index=False)
    print(f"✅ Saved {out_path} rows={len(df):,}")

def main():
    print("📘 Parsing LANL partial datasets (proc, flows, dns) - memory friendly")
    t0 = time.time()
    aggregate_proc()
    aggregate_flows()
    aggregate_dns()
    print("All done. elapsed {:.0f}s".format(time.time()-t0))

if __name__ == "__main__":
    main()

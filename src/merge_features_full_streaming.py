#!/usr/bin/env python3
"""
Memory-safe merge with support for flows/dns keyed by computer or by user.
Writes data/features_user_day_full.parquet
"""
import os
import gzip
import csv
from collections import defaultdict
import pyarrow.parquet as pq
import pandas as pd

# Input files (expected)
F_BASE = "data/features_user_day.parquet"        # user, day, base features
F_PROC = "data/proc_user_day.parquet"            # user, day, proc features
F_FLOWS = "data/flows_computer_day.parquet"      # maybe user/day OR computer/day
F_DNS = "data/dns_computer_day.parquet"          # maybe user/day OR computer/day
AUTH = "data/auth.txt.gz"                        # for mapping user->computers per day (if needed)

OUT = "data/features_user_day_full.parquet"

def load_parquet_df(path):
    if not os.path.exists(path):
        print(f"⚠️  Missing file: {path} — returning empty DataFrame")
        return pd.DataFrame()
    print(f"Loading parquet (to pandas) {path} ...")
    # use pyarrow + to_pandas
    table = pq.read_table(path)
    df = table.to_pandas()
    df = df.fillna(0)
    print(f" -> shape {df.shape}")
    return df

def build_user_computers_map(auth_path):
    """
    Parse auth.txt.gz and build mapping: (user, day) -> set(computers)
    day uses integer bucket: time // 86400 (same logic your fe script uses)
    """
    print("Building (user,day) -> computers map from auth file ...")
    mp = defaultdict(set)
    if not os.path.exists(auth_path):
        print("Auth file not found:", auth_path)
        return mp
    with gzip.open(auth_path, "rt", errors="ignore") as f:
        rdr = csv.reader(f)
        for i, row in enumerate(rdr):
            # expected auth row: time,source user@domain,destination user@domain,source computer,destination computer, ...
            if not row:
                continue
            try:
                t = int(row[0])
            except:
                continue
            day = t // (24*3600)
            # choose source user and source computer as mapping (consistent with FE)
            # row[1] = source user@domain, row[3] = source computer
            if len(row) >= 4:
                user = row[1]
                comp = row[3]
                mp[(user, day)].add(comp)
            if i and (i % 5_000_000 == 0):
                print(f" read {i} lines ... unique user-day keys: {len(mp)}")
    print(f"Built map with {len(mp)} user-day keys")
    return mp

def dict_from_df(df, key_cols):
    """Return dict keyed by tuple(key_cols) -> row-dict"""
    d = {}
    if df.empty:
        return d
    for _, row in df.iterrows():
        key = tuple(row[col] for col in key_cols)
        d[key] = row.to_dict()
    return d

def main():
    # load base user/day features (small)
    base = load_parquet_df(F_BASE)
    if base.empty:
        print("Base features missing or empty — aborting.")
        return

    # load proc (user/day) into dict
    proc_df = load_parquet_df(F_PROC)
    proc_dict = dict_from_df(proc_df, ["user", "day"]) if not proc_df.empty else {}

    # load flows and dns (detect keys)
    flows_df = load_parquet_df(F_FLOWS)
    dns_df = load_parquet_df(F_DNS)

    # determine keys for flows/dns
    flows_key = None
    if not flows_df.empty:
        if "user" in flows_df.columns and "day" in flows_df.columns:
            flows_key = ("user", "day")
        elif "computer" in flows_df.columns and "day" in flows_df.columns:
            flows_key = ("computer", "day")
        else:
            print("Warning: flows file doesn't contain user/day or computer/day columns. Ignoring flows.")
    dns_key = None
    if not dns_df.empty:
        if "user" in dns_df.columns and "day" in dns_df.columns:
            dns_key = ("user", "day")
        elif "computer" in dns_df.columns and "day" in dns_df.columns:
            dns_key = ("computer", "day")
        else:
            print("Warning: dns file doesn't contain user/day or computer/day columns. Ignoring dns.")

    # If flows/dns are keyed by computer we need mapping from user->computers per day
    need_user_computer_map = (flows_key == ("computer","day")) or (dns_key == ("computer","day"))
    user_comp_map = {}
    if need_user_computer_map:
        user_comp_map = build_user_computers_map(AUTH)

    # build dicts
    flows_dict = {}
    dns_dict = {}
    if flows_key == ("user","day"):
        flows_dict = dict_from_df(flows_df, ["user","day"])
    elif flows_key == ("computer","day"):
        # keep computer->row mapping
        flows_dict = dict_from_df(flows_df, ["computer","day"])

    if dns_key == ("user","day"):
        dns_dict = dict_from_df(dns_df, ["user","day"])
    elif dns_key == ("computer","day"):
        dns_dict = dict_from_df(dns_df, ["computer","day"])

    # now stream merge base rows
    out_rows = []
    print("Streaming merge over base user/day rows ...")
    for _, row in base.iterrows():
        key = (row["user"], row["day"])
        out = row.to_dict()

        # merge proc (user/day)
        if key in proc_dict:
            # merge any proc fields except user/day duplicates
            for k,v in proc_dict[key].items():
                if k in ("user","day"): continue
                out.setdefault(k, v)

        # merge flows
        if flows_key == ("user","day"):
            if key in flows_dict:
                for k,v in flows_dict[key].items():
                    if k in ("user","day"): continue
                    out.setdefault(k, v)
        elif flows_key == ("computer","day"):
            # aggregate across computers that this user used on this day
            comps = user_comp_map.get(key, set())
            # initialize numeric fields to 0 if any
            agg = {}
            if comps:
                for comp in comps:
                    fkey = (comp, row["day"])
                    if fkey in flows_dict:
                        for k,v in flows_dict[fkey].items():
                            if k in ("computer","day"): continue
                            agg[k] = agg.get(k, 0) + (v if isinstance(v,(int,float)) else 0)
                # merge aggregated fields
                for k,v in agg.items():
                    out.setdefault(k, v)

        # merge dns similarly
        if dns_key == ("user","day"):
            if key in dns_dict:
                for k,v in dns_dict[key].items():
                    if k in ("user","day"): continue
                    out.setdefault(k, v)
        elif dns_key == ("computer","day"):
            comps = user_comp_map.get(key, set())
            agg = {}
            if comps:
                for comp in comps:
                    dkey = (comp, row["day"])
                    if dkey in dns_dict:
                        for k,v in dns_dict[dkey].items():
                            if k in ("computer","day"): continue
                            agg[k] = agg.get(k, 0) + (v if isinstance(v,(int,float)) else 0)
                for k,v in agg.items():
                    out.setdefault(k, v)

        out_rows.append(out)

    print(f"Final merged rows: {len(out_rows)} — writing to {OUT}")
    pd.DataFrame(out_rows).to_parquet(OUT, index=False)
    print("✅ Saved", OUT)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import pandas as pd

MIN_VNFS = 2
SYNC_TOL_SEC = 60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--min_vnfs", type=int, default=2)
    ap.add_argument("--sync_tol_sec", type=int, default=60)
    args = ap.parse_args()

    in_file = Path(args.in_csv)
    out_file = Path(args.out_csv)

    df = pd.read_csv(in_file, parse_dates=["timestamp"])
    df = df[df["alarm"] == 1].copy()

    if len(df) == 0:
        out = pd.DataFrame(columns=["timestamp", "vnf_id", "score", "threshold", "alarm", "topk_metrics", "topk_times"])
        out.to_csv(out_file, index=False)
        print(f"No alarms found. Empty file written: {out_file}")
        return

    df = df.sort_values("timestamp").reset_index(drop=True)
    rows = []

    for i in range(len(df)):
        t = df.loc[i, "timestamp"]

        local = df[
            (df["timestamp"] >= t - pd.Timedelta(seconds=args.sync_tol_sec)) &
            (df["timestamp"] <= t + pd.Timedelta(seconds=args.sync_tol_sec))
        ]

        if local["vnf_id"].nunique() >= args.min_vnfs:
            rows.append({
                "timestamp": t,
                "vnf_id": 0,
                "score": float(local["score"].mean()) if "score" in local.columns else 1.0,
                "threshold": float(local["threshold"].mean()) if "threshold" in local.columns else 0.0,
                "alarm": 1,
                "topk_metrics": "",
                "topk_times": ""
            })

    out = pd.DataFrame(rows)
    if len(out) > 0:
        out = out.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")

    out.to_csv(out_file, index=False)
    print(f"Wrote: {out_file}")
    print(f"Total chain alarms: {len(out)}")


if __name__ == "__main__":
    main()
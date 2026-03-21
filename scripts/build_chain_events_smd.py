#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
from pathlib import Path

IN_FILE = Path("data/smd/processed/events_smd.csv")
OUT_FILE = Path("data/smd/processed/events_smd_chain.csv")

MIN_VNFS = 2
SYNC_TOL_SEC = 60


def main():
    df = pd.read_csv(IN_FILE, parse_dates=["start_ts", "end_ts"])
    df = df.sort_values("start_ts").reset_index(drop=True)

    rows = []
    used = [False] * len(df)

    for i in range(len(df)):
        if used[i]:
            continue

        base_start = df.loc[i, "start_ts"]
        group = [i]

        for j in range(i + 1, len(df)):
            dt = abs((df.loc[j, "start_ts"] - base_start).total_seconds())
            if dt <= SYNC_TOL_SEC:
                group.append(j)

        vnfs = df.loc[group, "vnf_id"].unique()

        if len(vnfs) >= MIN_VNFS:
            for g in group:
                used[g] = True

            rows.append({
                "vnf_id": 0,
                "start_ts": df.loc[group, "start_ts"].min(),
                "end_ts": df.loc[group, "end_ts"].max(),
                "type": "SMD_chain_anomaly",
                "affected_metrics": ""
            })

    out = pd.DataFrame(rows, columns=["vnf_id", "start_ts", "end_ts", "type", "affected_metrics"])
    out.to_csv(OUT_FILE, index=False)

    print(f"Wrote: {OUT_FILE}")
    print(f"Total chain GT events: {len(out)}")


if __name__ == "__main__":
    main()
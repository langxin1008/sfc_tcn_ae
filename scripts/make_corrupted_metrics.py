#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def add_gaussian_noise(df: pd.DataFrame, metric_cols, noise_ratio: float):
    out = df.copy()
    for c in metric_cols:
        std = out[c].std()
        noise = np.random.normal(loc=0.0, scale=noise_ratio * std, size=len(out))
        out[c] = out[c] + noise
    return out


def add_missing_and_impute(df: pd.DataFrame, metric_cols, missing_ratio: float):
    out = df.copy()
    mask = np.random.rand(len(out), len(metric_cols)) < missing_ratio

    for j, c in enumerate(metric_cols):
        out.loc[mask[:, j], c] = np.nan

    # 简单插补：ffill + bfill
    out[metric_cols] = out[metric_cols].fillna(method="ffill").fillna(method="bfill")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", default="data/metrics.csv")
    ap.add_argument("--out_noise_csv", default="data/metrics_noise5.csv")
    ap.add_argument("--out_missing_csv", default="data/metrics_missing10.csv")
    ap.add_argument("--noise_ratio", type=float, default=0.05)
    ap.add_argument("--missing_ratio", type=float, default=0.10)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv, parse_dates=["timestamp"])
    metric_cols = [c for c in df.columns if c not in ["timestamp", "vnf_id"]]

    df_noise = add_gaussian_noise(df, metric_cols, args.noise_ratio)
    df_missing = add_missing_and_impute(df, metric_cols, args.missing_ratio)

    Path(args.out_noise_csv).parent.mkdir(parents=True, exist_ok=True)
    df_noise.to_csv(args.out_noise_csv, index=False)
    df_missing.to_csv(args.out_missing_csv, index=False)

    print(f"Wrote: {args.out_noise_csv}")
    print(f"Wrote: {args.out_missing_csv}")


if __name__ == "__main__":
    main()
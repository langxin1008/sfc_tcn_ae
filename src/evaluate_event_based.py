#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import numpy as np
import pandas as pd

from utils import load_config
from evaluate import build_gt_events, evaluate_event_based  # reuse existing implementation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--alarms_csv", default="outputs/alarms.csv")
    ap.add_argument("--events_csv", default="data/events.csv")
    ap.add_argument("--out_json", default="outputs/eval_event_based.json")

    ap.add_argument("--merge_gap_sec", type=int, default=None,
                    help="Merge gap for alarm episodes (seconds). Default=2*sampling_sec*window_stride")
    ap.add_argument("--early_tol_sec", type=int, default=0,
                    help="Allow alarm episode to start early by this tolerance for matching.")
    ap.add_argument("--late_tol_sec", type=int, default=None,
                    help="Allow alarm episode to end late by this tolerance for matching. Default=window_len*sampling_sec")
    args = ap.parse_args()

    cfg = load_config(args.config)

    alarms = pd.read_csv(args.alarms_csv, parse_dates=["timestamp"])
    events = pd.read_csv(args.events_csv, parse_dates=["start_ts", "end_ts"])

    sampling_sec = int(cfg.get("sampling_sec", 10))
    stride = int(cfg.get("window_stride", 1))
    wlen = int(cfg.get("window_len", 60))

    merge_gap_sec = int(args.merge_gap_sec) if args.merge_gap_sec is not None else int(2 * sampling_sec * stride)
    late_tol_sec = int(args.late_tol_sec) if args.late_tol_sec is not None else int(wlen * sampling_sec)

    gt_events = build_gt_events(events)
    evm = evaluate_event_based(
        alarms_df=alarms,
        gt_events=gt_events,
        merge_gap_sec=merge_gap_sec,
        early_tol_sec=int(args.early_tol_sec),
        late_tol_sec=late_tol_sec,
    )

    evm["_params"] = {
        "merge_gap_sec": int(merge_gap_sec),
        "early_tol_sec": int(args.early_tol_sec),
        "late_tol_sec": int(late_tol_sec),
    }

    print("=== Event-based Metrics (GT is event intervals; alarms merged into episodes) ===")
    print(f"Merge gap (sec):      {merge_gap_sec}")
    print(f"Early tol (sec):      {int(args.early_tol_sec)}")
    print(f"Late tol (sec):       {late_tol_sec}")
    print(f"Total GT events:      {evm['total_events']}")
    print(f"Total alarm episodes: {evm['total_alarm_episodes']}")
    print(f"Matched GT events:    {evm['matched_events']}")
    print(f"Matched episodes:     {evm['matched_alarm_episodes']}")
    print(f"Event Precision:      {evm['event_precision']:.4f}")
    print(f"Event Recall:         {evm['event_recall']:.4f}")
    print(f"Event F1:             {evm['event_f1']:.4f}")

    if evm["delay_mean_sec"] is not None:
        print(f"Delay mean (sec):     {evm['delay_mean_sec']:.1f}")
        print(f"Delay median (sec):   {evm['delay_median_sec']:.1f}")
    else:
        print("Delay mean/median:    N/A")

    if evm["hit_mean"] is None:
        print("Event Hit@K:          N/A")
    else:
        print(f"Event Hit@K:          {evm['hit_mean']:.4f}")
        hit_by_t = evm["hit_by_type"]
        for typ in sorted(hit_by_t.keys()):
            arr = hit_by_t[typ]
            print(f"  {typ}: {float(np.mean(arr)):.4f} (n={len(arr)})")

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(evm, f, ensure_ascii=False, indent=2)
    print(f"\nWrote: {args.out_json}")


if __name__ == "__main__":
    main()

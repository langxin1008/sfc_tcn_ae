#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from utils import load_config


def parse_metrics_str(s: str) -> List[str]:
    if not isinstance(s, str) or len(s) == 0:
        return []
    return [x for x in s.split("|") if x]


def build_event_index(events_df: pd.DataFrame) -> Dict[int, List[Tuple[pd.Timestamp, pd.Timestamp, str, List[str]]]]:
    idx: Dict[int, List[Tuple[pd.Timestamp, pd.Timestamp, str, List[str]]]] = {}
    for _, r in events_df.iterrows():
        v = int(r["vnf_id"])
        idx.setdefault(v, []).append(
            (r["start_ts"], r["end_ts"], str(r["type"]), parse_metrics_str(str(r.get("affected_metrics", ""))))
        )
    for v in idx:
        idx[v].sort(key=lambda x: x[0])
    return idx


def overlaps(a_start: pd.Timestamp, a_end: pd.Timestamp, b_start: pd.Timestamp, b_end: pd.Timestamp) -> bool:
    return not (a_end < b_start or b_end < a_start)


def window_label_and_overlaps(
    vnf_id: int,
    win_start: pd.Timestamp,
    win_end: pd.Timestamp,
    event_index: Dict[int, List[Tuple[pd.Timestamp, pd.Timestamp, str, List[str]]]],
) -> Tuple[int, List[Tuple[str, List[str]]]]:
    ov = []
    for (s, e, typ, metrics) in event_index.get(vnf_id, []):
        if overlaps(win_start, win_end, s, e):
            ov.append((typ, metrics))
    return (1 if ov else 0), ov


def best_hit(topk: List[str], overlaps_info: List[Tuple[str, List[str]]]) -> float:
    if not overlaps_info:
        return float("nan")
    topk_set = set(topk)
    best = 0.0
    for _typ, metrics in overlaps_info:
        mset = set(metrics)
        if len(mset) == 0:
            continue
        hit = len(topk_set & mset) / float(len(mset))
        best = max(best, hit)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--alarms_csv", default="outputs/alarms.csv")
    ap.add_argument("--events_csv", default="data/events.csv")
    ap.add_argument("--out_json", default="outputs/eval_window_level.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    sampling_sec = int(cfg["sampling_sec"])
    window_len = int(cfg["window_len"])

    alarms = pd.read_csv(args.alarms_csv, parse_dates=["timestamp"])
    events = pd.read_csv(args.events_csv, parse_dates=["start_ts", "end_ts"])

    event_index = build_event_index(events)

    y_true = []
    y_pred = []
    y_score = []

    hit_list = []
    hit_by_type: Dict[str, List[float]] = {}

    for _, row in alarms.iterrows():
        ts_end = pd.Timestamp(row["timestamp"])
        v = int(row["vnf_id"])
        alarm = int(row["alarm"])
        score = float(row["score"])
        topk = parse_metrics_str(str(row.get("topk_metrics", "")))

        win_start = ts_end - pd.Timedelta(seconds=int((window_len - 1) * sampling_sec))
        win_end = ts_end

        label, ov = window_label_and_overlaps(v, win_start, win_end, event_index)
        y_true.append(label)
        y_pred.append(alarm)
        y_score.append(score)

        # explainability only on TPs (alarm==1 and label==1)
        if alarm == 1 and label == 1:
            h = best_hit(topk, ov)
            if not np.isnan(h):
                hit_list.append(h)
                for typ, _m in ov:
                    hit_by_type.setdefault(typ, []).append(h)

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_score = np.asarray(y_score, dtype=float)

    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) == 2 else None
    hit_mean = float(np.nanmean(hit_list)) if len(hit_list) else None

    print("=== Window-level Metrics (label by window interval overlap with GT events) ===")
    print(f"Window len (points): {window_len}")
    print(f"Sampling sec:        {sampling_sec}")
    print(f"Precision:           {p:.4f}")
    print(f"Recall:              {r:.4f}")
    print(f"F1:                  {f1:.4f}")
    if auc is None:
        print("AUC:                 N/A (single-class ground truth)")
    else:
        print(f"AUC:                 {auc:.4f}")

    print("\n=== Explainability (Hit@K over true-positive windows) ===")
    if hit_mean is None:
        print("Hit@K:               N/A (no true-positive windows)")
    else:
        print(f"Hit@K:               {hit_mean:.4f}")
        for typ in sorted(hit_by_type.keys()):
            arr = hit_by_type[typ]
            print(f"  {typ}: {float(np.mean(arr)):.4f} (n={len(arr)})")

    out = {
        "mode": "window_level",
        "window_len": window_len,
        "sampling_sec": sampling_sec,
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "auc": auc,
        "hit_mean": hit_mean,
        "hit_by_type": {k: {"mean": float(np.mean(v)), "n": int(len(v))} for k, v in hit_by_type.items()},
        "n_windows": int(len(y_true)),
        "pos_rate": float(np.mean(y_true)),
        "alarm_rate": float(np.mean(y_pred)),
    }

    import json
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nWrote: {args.out_json}")


if __name__ == "__main__":
    main()

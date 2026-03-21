import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from models import TCNAutoEncoder
from utils import load_config, ensure_dir, split_mask_by_days

# Reuse existing logic from your project
from detect import compute_window_scores, rolling_quantile
from detect_baselines import (
    train_lstm_ae,
    lstm_ae_window_df,
    infer_device,
)
from evaluate import build_gt_events, evaluate_event_based


def run_online_threshold(
    scores_df: pd.DataFrame,
    ts_series: pd.Series,
    vnf_id: int,
    hist_seed: List[float],
    W: int,
    q: float,
) -> pd.DataFrame:
    """
    Convert window scores to alarms using the same online quantile threshold logic.
    """
    from collections import deque

    hist = deque(maxlen=W)
    for s in hist_seed[-W:]:
        hist.append(float(s))

    rows = []
    for _, row in scores_df.iterrows():
        score = float(row["score"])

        if len(hist) < max(30, W // 10):
            theta = rolling_quantile(list(hist), q) if len(hist) > 0 else float("inf")
        else:
            theta = rolling_quantile(list(hist), q)

        alarm = 1 if score > theta else 0
        end_pos = int(row["end_pos"])
        ts_end = ts_series.iloc[end_pos]

        rows.append({
            "timestamp": ts_end,
            "vnf_id": int(vnf_id),
            "score": score,
            "threshold": theta,
            "alarm": alarm,
            "topk_metrics": row.get("topk_metrics", ""),
            "topk_times": row.get("topk_times", ""),
        })

        hist.append(score)

    return pd.DataFrame(rows)


def load_tcn_model_for_vnf(
    cfg: Dict,
    models_dir: Path,
    vnf_id: int,
    device: str,
) -> Tuple[TCNAutoEncoder, np.ndarray, np.ndarray]:
    """
    Load trained TCN model and scaler for one VNF.
    """
    vdir = models_dir / f"vnf_{vnf_id}"
    scaler = np.load(vdir / "scaler.npz")
    mu, sigma = scaler["mu"], scaler["sigma"]

    model = TCNAutoEncoder(
        channels=len(cfg["metric_names"]),
        hidden=int(cfg["model"]["tcn_hidden"]),
        levels=int(cfg["model"]["tcn_levels"]),
        kernel_size=int(cfg["model"]["kernel_size"]),
        dropout=float(cfg["model"]["dropout"]),
    ).to(device)

    state = torch.load(vdir / "model.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model, mu, sigma


def build_tcn_alarms(
    cfg: Dict,
    metrics_csv: str,
    models_dir: str,
    device: str,
) -> pd.DataFrame:
    """
    Generate alarms.csv for TCN-AE using the same logic as detect.py.
    """
    metric_names: List[str] = cfg["metric_names"]
    sampling_sec = int(cfg["sampling_sec"])
    window_len = int(cfg["window_len"])
    stride = int(cfg["window_stride"])

    W_hours = int(cfg["threshold"]["rolling_window_hours"])
    W = int((W_hours * 3600) // sampling_sec)
    q = float(cfg["threshold"]["quantile_q"])
    warm_start = bool(cfg["threshold"]["warm_start_from_val"])

    topk_m = int(cfg["explain"]["topk_metrics"])
    topk_t = int(cfg["explain"]["topk_times"])

    df = pd.read_csv(metrics_csv, parse_dates=["timestamp"])
    all_alarms = []

    for vnf_id in range(1, int(cfg["vnf_count"]) + 1):
        df_i = df[df["vnf_id"] == vnf_id].sort_values("timestamp").reset_index(drop=True)
        x_all = df_i[metric_names].to_numpy(dtype=np.float64)
        ts_all = df_i["timestamp"]

        train_mask, val_mask, test_mask = split_mask_by_days(
            len(df_i), sampling_sec, cfg["train_days"], cfg["val_days"], cfg["test_days"]
        )

        model, mu, sigma = load_tcn_model_for_vnf(cfg, Path(models_dir), vnf_id, device)
        x_std = (x_all - mu) / (sigma + 1e-8)

        x_val = x_std[val_mask]
        x_test = x_std[test_mask]
        ts_val = ts_all[val_mask].reset_index(drop=True)
        ts_test = ts_all[test_mask].reset_index(drop=True)

        val_scores_df = compute_window_scores(
            model=model,
            x=x_val,
            window_len=window_len,
            stride=stride,
            device=device,
            metric_names=metric_names,
            topk_m=topk_m,
            topk_t=topk_t,
        )
        test_scores_df = compute_window_scores(
            model=model,
            x=x_test,
            window_len=window_len,
            stride=stride,
            device=device,
            metric_names=metric_names,
            topk_m=topk_m,
            topk_t=topk_t,
        )

        hist_seed = val_scores_df["score"].to_list() if (warm_start and len(val_scores_df) > 0) else []

        alarms_df = run_online_threshold(
            scores_df=test_scores_df,
            ts_series=ts_test,
            vnf_id=vnf_id,
            hist_seed=hist_seed,
            W=W,
            q=q,
        )
        all_alarms.append(alarms_df)

    return pd.concat(all_alarms, ignore_index=True) if len(all_alarms) else pd.DataFrame()


def build_lstm_alarms(
    cfg: Dict,
    metrics_csv: str,
    device: str,
) -> pd.DataFrame:
    """
    Generate alarms.csv for LSTM-AE using the same logic as detect_baselines.py.
    """
    metric_names: List[str] = cfg["metric_names"]
    sampling_sec = int(cfg["sampling_sec"])
    window_len = int(cfg["window_len"])
    stride = int(cfg["window_stride"])

    W_hours = int(cfg["threshold"]["rolling_window_hours"])
    W = int((W_hours * 3600) // sampling_sec)
    q = float(cfg["threshold"]["quantile_q"])
    warm_start = bool(cfg["threshold"]["warm_start_from_val"])

    topk_m = int(cfg["explain"]["topk_metrics"])
    topk_t = int(cfg["explain"]["topk_times"])

    lstm_cfg = (cfg.get("baseline", {}) or {}).get("lstm_ae", {}) or {}
    hidden_size = int(lstm_cfg.get("hidden_size", 64))
    num_layers = int(lstm_cfg.get("num_layers", 1))
    dropout = float(lstm_cfg.get("dropout", 0.0))
    batch_size = int(lstm_cfg.get("batch_size", 256))
    lr = float(lstm_cfg.get("lr", 1e-3))
    epochs = int(lstm_cfg.get("epochs", 15))
    seq_len = int(lstm_cfg.get("seq_len", window_len))
    device = infer_device(str(lstm_cfg.get("device", device)))

    df = pd.read_csv(metrics_csv, parse_dates=["timestamp"])
    all_alarms = []

    for vnf_id in range(1, int(cfg["vnf_count"]) + 1):
        df_i = df[df["vnf_id"] == vnf_id].sort_values("timestamp").reset_index(drop=True)
        x_all = df_i[metric_names].to_numpy(dtype=np.float64)
        ts_all = df_i["timestamp"]

        train_mask, val_mask, test_mask = split_mask_by_days(
            len(df_i), sampling_sec, cfg["train_days"], cfg["val_days"], cfg["test_days"]
        )

        x_train = x_all[train_mask]
        x_val = x_all[val_mask]
        x_test = x_all[test_mask]
        ts_val = ts_all[val_mask].reset_index(drop=True)
        ts_test = ts_all[test_mask].reset_index(drop=True)

        mu = x_train.mean(axis=0)
        sigma = x_train.std(axis=0) + 1e-8

        x_train_std = (x_train - mu) / sigma
        x_val_std = (x_val - mu) / sigma
        x_test_std = (x_test - mu) / sigma

        model = train_lstm_ae(
            x_train_std=x_train_std,
            seq_len=seq_len,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_size=batch_size,
            lr=lr,
            epochs=epochs,
            device=device,
        )

        val_scores_df = lstm_ae_window_df(
            model=model,
            x_eval_std=x_val_std,
            window_len=window_len,
            stride=stride,
            metric_names=metric_names,
            topk_m=topk_m,
            topk_t=topk_t,
            device=device,
        )
        test_scores_df = lstm_ae_window_df(
            model=model,
            x_eval_std=x_test_std,
            window_len=window_len,
            stride=stride,
            metric_names=metric_names,
            topk_m=topk_m,
            topk_t=topk_t,
            device=device,
        )

        hist_seed = val_scores_df["score"].to_list() if (warm_start and len(val_scores_df) > 0) else []

        alarms_df = run_online_threshold(
            scores_df=test_scores_df,
            ts_series=ts_test,
            vnf_id=vnf_id,
            hist_seed=hist_seed,
            W=W,
            q=q,
        )
        all_alarms.append(alarms_df)

    return pd.concat(all_alarms, ignore_index=True) if len(all_alarms) else pd.DataFrame()


def evaluate_one_variant(
    alarms_df: pd.DataFrame,
    events_csv: str,
    merge_gap_sec: int,
    early_tol_sec: int,
    late_tol_sec: int,
) -> Dict[str, object]:
    events = pd.read_csv(events_csv, parse_dates=["start_ts", "end_ts"])
    gt_events = build_gt_events(events)
    evm = evaluate_event_based(
        alarms_df=alarms_df,
        gt_events=gt_events,
        merge_gap_sec=merge_gap_sec,
        early_tol_sec=early_tol_sec,
        late_tol_sec=late_tol_sec,
    )
    return evm


def metric_row(name: str, evm: Dict[str, object]) -> Dict[str, object]:
    return {
        "method": name,
        "event_precision": evm["event_precision"],
        "event_recall": evm["event_recall"],
        "event_f1": evm["event_f1"],
        "delay_mean_sec": evm["delay_mean_sec"],
        "delay_median_sec": evm["delay_median_sec"],
        "num_alarm_episodes": evm["total_alarm_episodes"],
        "matched_events": evm["matched_events"],
        "total_events": evm["total_events"],
        "hit_mean": evm["hit_mean"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--metrics_csv", default="data/metrics.csv")
    ap.add_argument("--events_csv", default="data/events.csv")
    ap.add_argument("--models_dir", default="outputs/models")
    ap.add_argument("--out_dir", default="outputs/ablation")
    ap.add_argument("--device", default="cpu")

    # event-eval params
    ap.add_argument("--merge_gap_sec", type=int, default=900,
                    help="With-aggregation merge gap, e.g. 900s in your paper.")
    ap.add_argument("--early_tol_sec", type=int, default=0)
    ap.add_argument("--late_tol_sec", type=int, default=300,
                    help="Late tolerance, e.g. 300s in your paper.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ensure_dir(args.out_dir)
    out_dir = Path(args.out_dir)

    sampling_sec = int(cfg["sampling_sec"])
    stride = int(cfg["window_stride"])

    # 'w/o aggregation' = only merge directly adjacent alarm windows
    # Because alarms are stamped at window-end times, adjacent windows are spaced by stride * sampling_sec.
    noagg_gap_sec = stride * sampling_sec

    print("==== Building alarms for TCN-AE ====")
    alarms_tcn = build_tcn_alarms(
        cfg=cfg,
        metrics_csv=args.metrics_csv,
        models_dir=args.models_dir,
        device=args.device,
    )
    tcn_alarm_path = out_dir / "alarms_tcn.csv"
    alarms_tcn.to_csv(tcn_alarm_path, index=False)
    print(f"Wrote: {tcn_alarm_path}")

    print("==== Building alarms for LSTM-AE ====")
    alarms_lstm = build_lstm_alarms(
        cfg=cfg,
        metrics_csv=args.metrics_csv,
        device=args.device,
    )
    lstm_alarm_path = out_dir / "alarms_lstm_ae.csv"
    alarms_lstm.to_csv(lstm_alarm_path, index=False)
    print(f"Wrote: {lstm_alarm_path}")

    variants = [
        ("LSTM-AE w/o aggregation", alarms_lstm, noagg_gap_sec),
        ("LSTM-AE + aggregation", alarms_lstm, args.merge_gap_sec),
        ("TCN-AE w/o aggregation", alarms_tcn, noagg_gap_sec),
        ("TCN-AE + aggregation", alarms_tcn, args.merge_gap_sec),
    ]

    summary_rows = []
    all_results = {}

    for name, alarms_df, mgap in variants:
        print(f"\n==== Evaluating: {name} (merge_gap_sec={mgap}) ====")
        evm = evaluate_one_variant(
            alarms_df=alarms_df,
            events_csv=args.events_csv,
            merge_gap_sec=int(mgap),
            early_tol_sec=int(args.early_tol_sec),
            late_tol_sec=int(args.late_tol_sec),
        )
        evm["_params"] = {
            "merge_gap_sec": int(mgap),
            "early_tol_sec": int(args.early_tol_sec),
            "late_tol_sec": int(args.late_tol_sec),
        }
        all_results[name] = evm
        summary_rows.append(metric_row(name, evm))

        print(f"Event Precision:    {evm['event_precision']:.4f}")
        print(f"Event Recall:       {evm['event_recall']:.4f}")
        print(f"Event F1:           {evm['event_f1']:.4f}")
        print(f"Delay mean (sec):   {evm['delay_mean_sec']}")
        print(f"#Alarm episodes:    {evm['total_alarm_episodes']}")

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = out_dir / "ablation_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    summary_json = out_dir / "ablation_results.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)

    print("\n==== Done ====")
    print(f"Wrote: {summary_csv}")
    print(f"Wrote: {summary_json}")


if __name__ == "__main__":
    main()
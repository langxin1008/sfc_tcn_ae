import argparse

from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from models import TCNAutoEncoder
from utils import load_config, ensure_dir, split_mask_by_days


def rolling_quantile(vals: List[float], q: float) -> float:
    a = np.asarray(vals, dtype=np.float64)
    return float(np.quantile(a, q))


def compute_window_scores(model: TCNAutoEncoder, x: np.ndarray, window_len: int, stride: int, device: str,
                          metric_names: List[str], topk_m: int, topk_t: int) -> pd.DataFrame:
    """x is standardized (N, D). returns per-window results with timestamp index at window end."""
    model.eval()
    N, D = x.shape
    ends = np.arange(window_len - 1, N, stride)

    scores = []
    topk_metrics_list = []
    topk_times_list = []

    with torch.no_grad():
        for end in tqdm(ends, desc='scoring', leave=False):
            start = end - window_len + 1
            w = x[start:end + 1].astype(np.float32)  # (L, D)
            xb = torch.from_numpy(w).transpose(0, 1).unsqueeze(0).to(device)  # (1, D, L)
            yb, _ = model(xb)
            y = yb.squeeze(0).detach().cpu().numpy().transpose(1, 0)  # (L, D)

            err = np.abs(w - y)
            score = float(err.mean())
            scores.append(score)

            # Explainability
            c_metric = err.mean(axis=0)  # (D,)
            top_m_idx = np.argsort(-c_metric)[:topk_m]
            topk_metrics_list.append('|'.join([metric_names[i] for i in top_m_idx]))

            c_time = err.mean(axis=1)  # (L,)
            top_t_idx = np.argsort(-c_time)[:topk_t]
            topk_times_list.append('|'.join([str(int(i)) for i in top_t_idx]))  # offsets within window

    out = pd.DataFrame({
        'end_pos': ends,
        'score': scores,
        'topk_metrics': topk_metrics_list,
        'topk_times': topk_times_list,
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml')
    ap.add_argument('--metrics_csv', default='data/metrics.csv')
    ap.add_argument('--models_dir', default='outputs/models')
    ap.add_argument('--out_dir', default='outputs')
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    cfg = load_config(args.config)
    ensure_dir(args.out_dir)

    metric_names: List[str] = cfg['metric_names']
    sampling_sec = int(cfg['sampling_sec'])
    window_len = int(cfg['window_len'])
    stride = int(cfg['window_stride'])

    W_hours = int(cfg['threshold']['rolling_window_hours'])
    W = int((W_hours * 3600) // sampling_sec)
    q = float(cfg['threshold']['quantile_q'])
    warm_start = bool(cfg['threshold']['warm_start_from_val'])

    topk_m = int(cfg['explain']['topk_metrics'])
    topk_t = int(cfg['explain']['topk_times'])

    df = pd.read_csv(args.metrics_csv, parse_dates=['timestamp'])

    all_alarms = []

    for vnf_id in range(1, int(cfg['vnf_count']) + 1):
        df_i = df[df['vnf_id'] == vnf_id].sort_values('timestamp').reset_index(drop=True)
        x_all = df_i[metric_names].to_numpy(dtype=np.float64)
        ts_all = df_i['timestamp']

        train_mask, val_mask, test_mask = split_mask_by_days(len(df_i), sampling_sec, cfg['train_days'], cfg['val_days'], cfg['test_days'])

        # Load scaler + model
        vdir = Path(args.models_dir) / f"vnf_{vnf_id}"
        scaler = np.load(vdir / 'scaler.npz')
        mu, sigma = scaler['mu'], scaler['sigma']
        x_std = (x_all - mu) / sigma

        model = TCNAutoEncoder(
            channels=len(metric_names),
            hidden=int(cfg['model']['tcn_hidden']),
            levels=int(cfg['model']['tcn_levels']),
            kernel_size=int(cfg['model']['kernel_size']),
            dropout=float(cfg['model']['dropout']),
        ).to(args.device)

        state = torch.load(vdir / 'model.pt', map_location='cpu')
        model.load_state_dict(state)

        # Precompute window scores on val/test partitions, but keep end_pos relative to each partition for mapping
        # Build partition arrays
        x_val = x_std[val_mask]
        ts_val = ts_all[val_mask].reset_index(drop=True)
        x_test = x_std[test_mask]
        ts_test = ts_all[test_mask].reset_index(drop=True)

        val_scores_df = compute_window_scores(model, x_val, window_len, stride, args.device, metric_names, topk_m, topk_t)
        test_scores_df = compute_window_scores(model, x_test, window_len, stride, args.device, metric_names, topk_m, topk_t)

        # Warm-start deque with latest W scores from validation
        hist = deque(maxlen=W)
        if warm_start and len(val_scores_df) > 0:
            for s in val_scores_df['score'].to_list()[-W:]:
                hist.append(float(s))

        # Online thresholding on test
        alarms_rows = []
        for i, row in test_scores_df.iterrows():
            score = float(row['score'])
            if len(hist) < max(30, W // 10):
                # cold start fallback: use current hist quantile if exists, else inf
                theta = rolling_quantile(list(hist), q) if len(hist) > 0 else float('inf')
            else:
                theta = rolling_quantile(list(hist), q)

            alarm = 1 if score > theta else 0

            end_pos = int(row['end_pos'])
            ts_end = ts_test.iloc[end_pos]

            alarms_rows.append({
                'timestamp': ts_end,
                'vnf_id': vnf_id,
                'score': score,
                'threshold': theta,
                'alarm': alarm,
                'topk_metrics': row['topk_metrics'],
                'topk_times': row['topk_times'],
            })

            hist.append(score)

        all_alarms.append(pd.DataFrame(alarms_rows))

    alarms_df = pd.concat(all_alarms, ignore_index=True)
    out_path = Path(args.out_dir) / 'alarms.csv'
    alarms_df.to_csv(out_path, index=False)
    print(f"Wrote: {out_path}")


if __name__ == '__main__':
    main()

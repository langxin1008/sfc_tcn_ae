import argparse
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from tqdm import tqdm

from models_tranad import TranADWindow

from utils import load_config, ensure_dir, split_mask_by_days


def rolling_quantile(vals: List[float], q: float) -> float:
    a = np.asarray(vals, dtype=np.float64)
    return float(np.quantile(a, q))


def robust_zscore(x: np.ndarray, med: np.ndarray, mad: np.ndarray) -> np.ndarray:
    # 0.6745 * (x - med) / mad approximates z-score with robust scale.
    return 0.6745 * (x - med) / (mad + 1e-8)


def window_ends(n: int, window_len: int, stride: int) -> np.ndarray:
    if n < window_len:
        return np.asarray([], dtype=int)
    return np.arange(window_len - 1, n, stride, dtype=int)


def topk_join(names: List[str], idx: np.ndarray) -> str:
    return '|'.join([names[int(i)] for i in idx])


def topk_offsets(idx: np.ndarray) -> str:
    return '|'.join([str(int(i)) for i in idx])


def compute_window_scores_from_err(
    err: np.ndarray,
    ends: np.ndarray,
    window_len: int,
    metric_names: List[str],
    topk_m: int,
    topk_t: int,
) -> Tuple[List[float], List[str], List[str]]:
    """err is (N, D) point-wise error proxy (larger is worse)."""
    scores: List[float] = []
    topk_metrics_list: List[str] = []
    topk_times_list: List[str] = []

    for end in ends:
        start = end - window_len + 1
        werr = err[start:end + 1]
        score = float(werr.mean())
        scores.append(score)

        c_metric = werr.mean(axis=0)
        top_m_idx = np.argsort(-c_metric)[:topk_m]
        topk_metrics_list.append(topk_join(metric_names, top_m_idx))

        c_time = werr.mean(axis=1)
        top_t_idx = np.argsort(-c_time)[:topk_t]
        topk_times_list.append(topk_offsets(top_t_idx))

    return scores, topk_metrics_list, topk_times_list


def compute_3sigma_window_df(
    x_raw: np.ndarray,
    med: np.ndarray,
    mad: np.ndarray,
    window_len: int,
    stride: int,
    metric_names: List[str],
    topk_m: int,
    topk_t: int,
    score_mode: str = 'max',
) -> pd.DataFrame:
    """3-sigma baseline window scores.

    score_mode:
      - 'max': max(abs(z)) within the window (canonical 3-sigma decision)
      - 'mean': mean(abs(z)) within the window
    """
    z = np.abs(robust_zscore(x_raw, med, mad))
    ends = window_ends(len(x_raw), window_len, stride)
    if len(ends) == 0:
        return pd.DataFrame(columns=['end_pos', 'score', 'topk_metrics', 'topk_times'])

    scores: List[float] = []
    topk_metrics_list: List[str] = []
    topk_times_list: List[str] = []

    for end in ends:
        start = end - window_len + 1
        wz = z[start:end + 1]
        if score_mode == 'mean':
            score = float(wz.mean())
        else:
            score = float(np.max(wz))
        scores.append(score)

        c_metric = wz.mean(axis=0)
        top_m_idx = np.argsort(-c_metric)[:topk_m]
        topk_metrics_list.append(topk_join(metric_names, top_m_idx))

        c_time = wz.mean(axis=1)
        top_t_idx = np.argsort(-c_time)[:topk_t]
        topk_times_list.append(topk_offsets(top_t_idx))

    return pd.DataFrame({
        'end_pos': ends,
        'score': scores,
        'topk_metrics': topk_metrics_list,
        'topk_times': topk_times_list,
    })


def compute_iforest_window_df_from_point_scores(
    point_scores: np.ndarray,
    err_proxy_eval: np.ndarray,
    window_len: int,
    stride: int,
    metric_names: List[str],
    topk_m: int,
    topk_t: int,
) -> pd.DataFrame:

    ends = window_ends(len(point_scores), window_len, stride)
    if len(ends) == 0:
        return pd.DataFrame(columns=['end_pos', 'score', 'topk_metrics', 'topk_times'])

    scores: List[float] = []
    topk_metrics_list: List[str] = []
    topk_times_list: List[str] = []

    for end in ends:
        start = end - window_len + 1
        wscore = point_scores[start:end + 1]
        scores.append(float(np.mean(wscore)))

        # Explainability proxy from robust z-score abs values
        werr = err_proxy_eval[start:end + 1]
        c_metric = werr.mean(axis=0)
        top_m_idx = np.argsort(-c_metric)[:topk_m]
        topk_metrics_list.append(topk_join(metric_names, top_m_idx))

        c_time = werr.mean(axis=1)
        top_t_idx = np.argsort(-c_time)[:topk_t]
        topk_times_list.append(topk_offsets(top_t_idx))

    return pd.DataFrame({
        'end_pos': ends,
        'score': scores,
        'topk_metrics': topk_metrics_list,
        'topk_times': topk_times_list,
    })


class LSTMAE(nn.Module):
    def __init__(self, input_dim: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.enc = nn.LSTM(
            input_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dec = nn.LSTM(
            hidden_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.proj = nn.Linear(hidden_size, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        _, (h, _) = self.enc(x)
        h_last = h[-1]  # (B, H)
        z = h_last.unsqueeze(1).repeat(1, x.size(1), 1)  # (B, T, H)
        out, _ = self.dec(z)
        return self.proj(out)

def train_tranad_window(
    x_train_std: np.ndarray,
    seq_len: int,
    ff_dim: int,
    n_heads: int,
    n_layers: int,
    dropout: float,
    batch_size: int,
    lr: float,
    epochs: int,
    device: str,
) -> TranADWindow:
    device = infer_device(device)
    model = TranADWindow(
        input_dim=x_train_std.shape[1],
        seq_len=seq_len,
        ff_dim=ff_dim,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=dropout,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.L1Loss(reduction='mean')

    n = len(x_train_std)
    if n < seq_len:
        return model

    idx = np.arange(seq_len - 1, n)

    def batch_iter():
        perm = np.random.permutation(len(idx))
        for s in range(0, len(perm), batch_size):
            b = perm[s:s + batch_size]
            ends = idx[b]
            xs = []
            for e in ends:
                st = e - seq_len + 1
                xs.append(x_train_std[st:e + 1])   # (T, D)
            xb = torch.from_numpy(np.stack(xs, axis=0)).float()  # (B, T, D)
            yield xb

    model.train()
    for _ in range(epochs):
        for xb in batch_iter():
            xb = xb.to(device)
            xhat = model(xb)   # (B, T, D)
            loss = loss_fn(xhat, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()

    return model


@torch.no_grad()
def tranad_window_df(
    model: TranADWindow,
    x_eval_std: np.ndarray,
    window_len: int,
    stride: int,
    metric_names: List[str],
    topk_m: int,
    topk_t: int,
    device: str,
) -> pd.DataFrame:
    device = infer_device(device)
    model.eval()
    ends = window_ends(len(x_eval_std), window_len, stride)
    if len(ends) == 0:
        return pd.DataFrame(columns=['end_pos', 'score', 'topk_metrics', 'topk_times'])

    scores: List[float] = []
    topk_metrics_list: List[str] = []
    topk_times_list: List[str] = []

    for end in tqdm(ends, desc='tranad scoring', leave=False):
        start = end - window_len + 1
        w = x_eval_std[start:end + 1].astype(np.float32)             # (T, D)
        xb = torch.from_numpy(w).unsqueeze(0).to(device)             # (1, T, D)
        xhat = model(xb).squeeze(0).detach().cpu().numpy()           # (T, D)

        err = np.abs(w - xhat)
        scores.append(float(err.mean()))

        c_metric = err.mean(axis=0)
        top_m_idx = np.argsort(-c_metric)[:topk_m]
        topk_metrics_list.append(topk_join(metric_names, top_m_idx))

        c_time = err.mean(axis=1)
        top_t_idx = np.argsort(-c_time)[:topk_t]
        topk_times_list.append(topk_offsets(top_t_idx))

    return pd.DataFrame({
        'end_pos': ends,
        'score': scores,
        'topk_metrics': topk_metrics_list,
        'topk_times': topk_times_list,
    })

def infer_device(device: str) -> str:
    if device == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device


def train_lstm_ae(
    x_train_std: np.ndarray,
    seq_len: int,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    batch_size: int,
    lr: float,
    epochs: int,
    device: str,
) -> LSTMAE:
    device = infer_device(device)
    model = LSTMAE(input_dim=x_train_std.shape[1], hidden_size=hidden_size, num_layers=num_layers, dropout=dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.L1Loss(reduction='mean')

    # Build sequences
    n = len(x_train_std)
    if n < seq_len:
        return model
    idx = np.arange(seq_len - 1, n)

    def batch_iter():
        perm = np.random.permutation(len(idx))
        for s in range(0, len(perm), batch_size):
            b = perm[s:s + batch_size]
            ends = idx[b]
            xs = []
            for e in ends:
                st = e - seq_len + 1
                xs.append(x_train_std[st:e + 1])
            xb = torch.from_numpy(np.stack(xs, axis=0)).float()
            yield xb

    model.train()
    for _ in range(epochs):
        for xb in batch_iter():
            xb = xb.to(device)
            xhat = model(xb)
            loss = loss_fn(xhat, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def lstm_ae_window_df(
    model: LSTMAE,
    x_eval_std: np.ndarray,
    window_len: int,
    stride: int,
    metric_names: List[str],
    topk_m: int,
    topk_t: int,
    device: str,
) -> pd.DataFrame:
    device = infer_device(device)
    model.eval()
    ends = window_ends(len(x_eval_std), window_len, stride)
    if len(ends) == 0:
        return pd.DataFrame(columns=['end_pos', 'score', 'topk_metrics', 'topk_times'])

    scores: List[float] = []
    topk_metrics_list: List[str] = []
    topk_times_list: List[str] = []

    for end in tqdm(ends, desc='lstm_ae scoring', leave=False):
        start = end - window_len + 1
        w = x_eval_std[start:end + 1].astype(np.float32)
        xb = torch.from_numpy(w).unsqueeze(0).to(device)  # (1, T, D)
        xhat = model(xb).squeeze(0).detach().cpu().numpy()  # (T, D)
        err = np.abs(w - xhat)
        scores.append(float(err.mean()))

        c_metric = err.mean(axis=0)
        top_m_idx = np.argsort(-c_metric)[:topk_m]
        topk_metrics_list.append(topk_join(metric_names, top_m_idx))

        c_time = err.mean(axis=1)
        top_t_idx = np.argsort(-c_time)[:topk_t]
        topk_times_list.append(topk_offsets(top_t_idx))

    return pd.DataFrame({
        'end_pos': ends,
        'score': scores,
        'topk_metrics': topk_metrics_list,
        'topk_times': topk_times_list,
    })


def run_online_threshold(
    scores_df: pd.DataFrame,
    ts_series: pd.Series,
    vnf_id: int,
    hist_seed: List[float],
    W: int,
    q: float,
    sampling_sec: int,
    stride: int,
) -> pd.DataFrame:
    hist = deque(maxlen=W)
    for s in hist_seed[-W:]:
        hist.append(float(s))

    rows = []
    for _, row in scores_df.iterrows():
        score = float(row['score'])
        if len(hist) < max(30, W // 10):
            theta = rolling_quantile(list(hist), q) if len(hist) > 0 else float('inf')
        else:
            theta = rolling_quantile(list(hist), q)
        alarm = 1 if score > theta else 0

        end_pos = int(row['end_pos'])
        ts_end = ts_series.iloc[end_pos]

        rows.append({
            'timestamp': ts_end,
            'vnf_id': int(vnf_id),
            'score': score,
            'threshold': theta,
            'alarm': alarm,
            'topk_metrics': row.get('topk_metrics', ''),
            'topk_times': row.get('topk_times', ''),
        })
        hist.append(score)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml')
    ap.add_argument('--metrics_csv', default='data/metrics.csv')
    ap.add_argument('--out_dir', default='outputs')
    ap.add_argument('--device', default='auto', help='auto|cpu|cuda (for LSTM-AE)')
    ap.add_argument('--run', default='all', choices=['all', '3sigma', 'iforest', 'lstm_ae', 'tranad'])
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

    bcfg = cfg.get('baseline', {}) or {}
    robust = bool(bcfg.get('robust_zscore', True))
    sigma_z = float(bcfg.get('sigma_z', 3.0))
    iforest_params = (bcfg.get('iforest', {}) or {})
    lstm_cfg = (bcfg.get('lstm_ae', {}) or {})
    tranad_cfg = (bcfg.get('tranad', {}) or {})

    hidden_size = int(lstm_cfg.get('hidden_size', 64))
    num_layers = int(lstm_cfg.get('num_layers', 1))
    dropout = float(lstm_cfg.get('dropout', 0.0))
    batch_size = int(lstm_cfg.get('batch_size', 256))
    lr = float(lstm_cfg.get('lr', 1e-3))
    epochs = int(lstm_cfg.get('epochs', 15))
    seq_len = int(lstm_cfg.get('seq_len', window_len))
    device = str(lstm_cfg.get('device', args.device))

    tranad_ff_dim = int(tranad_cfg.get('ff_dim', 128))
    tranad_heads = int(tranad_cfg.get('n_heads', 1))
    tranad_layers = int(tranad_cfg.get('n_layers', 2))
    tranad_dropout = float(tranad_cfg.get('dropout', 0.1))
    tranad_batch_size = int(tranad_cfg.get('batch_size', 256))
    tranad_lr = float(tranad_cfg.get('lr', 1e-3))
    tranad_epochs = int(tranad_cfg.get('epochs', 15))
    tranad_seq_len = int(tranad_cfg.get('seq_len', window_len))
    tranad_device = str(tranad_cfg.get('device', args.device))

    df = pd.read_csv(args.metrics_csv, parse_dates=['timestamp'])

    all_3s = []
    all_if = []
    all_la = []
    all_tr = []

    for vnf_id in range(1, int(cfg['vnf_count']) + 1):
        df_i = df[df['vnf_id'] == vnf_id].sort_values('timestamp').reset_index(drop=True)
        x_all = df_i[metric_names].to_numpy(dtype=np.float64)
        ts_all = df_i['timestamp']

        train_mask, val_mask, test_mask = split_mask_by_days(
            len(df_i), sampling_sec, cfg['train_days'], cfg['val_days'], cfg['test_days']
        )

        x_train = x_all[train_mask]
        x_val = x_all[val_mask]
        x_test = x_all[test_mask]
        ts_val = ts_all[val_mask].reset_index(drop=True)
        ts_test = ts_all[test_mask].reset_index(drop=True)

        # Standard scaler (train only)
        mu = x_train.mean(axis=0)
        sigma = x_train.std(axis=0) + 1e-8
        x_train_std = (x_train - mu) / sigma
        x_val_std = (x_val - mu) / sigma
        x_test_std = (x_test - mu) / sigma

        # Robust z-score stats (train only) for 3-sigma + explainability proxy
        if robust:
            med = np.median(x_train, axis=0)
            mad = np.median(np.abs(x_train - med), axis=0) + 1e-8
        else:
            med = mu
            mad = sigma

        # ---------------- 3-sigma ----------------
        if args.run in ('all', '3sigma'):
            # score = max abs(z) over window; threshold = sigma_z
            test_3s_df = compute_3sigma_window_df(
                x_raw=x_test,
                med=med,
                mad=mad,
                window_len=window_len,
                stride=stride,
                metric_names=metric_names,
                topk_m=topk_m,
                topk_t=topk_t,
                score_mode='max',
            )
            rows = []
            for _, r in test_3s_df.iterrows():
                end_pos = int(r['end_pos'])
                ts_end = ts_test.iloc[end_pos]
                score = float(r['score'])
                rows.append({
                    'timestamp': ts_end,
                    'vnf_id': int(vnf_id),
                    'score': score,
                    'threshold': sigma_z,
                    'alarm': 1 if score > sigma_z else 0,
                    'topk_metrics': r.get('topk_metrics', ''),
                    'topk_times': r.get('topk_times', ''),
                })
            all_3s.append(pd.DataFrame(rows))

        # ---------------- Isolation Forest ----------------
        if args.run in ('all', 'iforest'):
            # Fit one iForest per VNF on train split
            model_if = IsolationForest(
                n_estimators=int(iforest_params.get('n_estimators', 200)),
                contamination=iforest_params.get('contamination', 'auto'),
                max_samples=iforest_params.get('max_samples', 'auto'),
                random_state=int(iforest_params.get('random_state', 42)),
                n_jobs=int(iforest_params.get('n_jobs', 1)),
            )
            model_if.fit(x_train_std)

            # sklearn score_samples: larger is more normal -> negate so larger is more anomalous
            ps_val = (-model_if.score_samples(x_val_std)).astype(np.float64)
            ps_test = (-model_if.score_samples(x_test_std)).astype(np.float64)

            # explainability proxy from robust z-score abs
            z_val = np.abs(robust_zscore(x_val, med, mad)) if len(x_val) else np.zeros((0, len(metric_names)))
            z_test = np.abs(robust_zscore(x_test, med, mad)) if len(x_test) else np.zeros((0, len(metric_names)))

            val_if_df = compute_iforest_window_df_from_point_scores(
                point_scores=ps_val,
                err_proxy_eval=z_val,
                window_len=window_len,
                stride=stride,
                metric_names=metric_names,
                topk_m=topk_m,
                topk_t=topk_t,
            )
            test_if_df = compute_iforest_window_df_from_point_scores(
                point_scores=ps_test,
                err_proxy_eval=z_test,
                window_len=window_len,
                stride=stride,
                metric_names=metric_names,
                topk_m=topk_m,
                topk_t=topk_t,
            )

            hist_seed = val_if_df['score'].to_list() if (warm_start and len(val_if_df) > 0) else []
            alarms_if = run_online_threshold(
                scores_df=test_if_df,
                ts_series=ts_test,
                vnf_id=vnf_id,
                hist_seed=hist_seed,
                W=W,
                q=q,
                sampling_sec=sampling_sec,
                stride=stride,
            )
            all_if.append(alarms_if)

        # ---------------- LSTM-AE ----------------
        if args.run in ('all', 'lstm_ae'):
            # train model on train_std sequences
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

            val_la_df = lstm_ae_window_df(
                model=model,
                x_eval_std=x_val_std,
                window_len=window_len,
                stride=stride,
                metric_names=metric_names,
                topk_m=topk_m,
                topk_t=topk_t,
                device=device,
            )
            test_la_df = lstm_ae_window_df(
                model=model,
                x_eval_std=x_test_std,
                window_len=window_len,
                stride=stride,
                metric_names=metric_names,
                topk_m=topk_m,
                topk_t=topk_t,
                device=device,
            )

            hist_seed = val_la_df['score'].to_list() if (warm_start and len(val_la_df) > 0) else []
            alarms_la = run_online_threshold(
                scores_df=test_la_df,
                ts_series=ts_test,
                vnf_id=vnf_id,
                hist_seed=hist_seed,
                W=W,
                q=q,
                sampling_sec=sampling_sec,
                stride=stride,
            )
            all_la.append(alarms_la)

        # ---------------- TranAD ----------------
        if args.run in ('all', 'tranad'):
            model_tr = train_tranad_window(
                x_train_std=x_train_std,
                seq_len=tranad_seq_len,
                ff_dim=tranad_ff_dim,
                n_heads=tranad_heads,
                n_layers=tranad_layers,
                dropout=tranad_dropout,
                batch_size=tranad_batch_size,
                lr=tranad_lr,
                epochs=tranad_epochs,
                device=tranad_device,
            )

            val_tr_df = tranad_window_df(
                model=model_tr,
                x_eval_std=x_val_std,
                window_len=window_len,
                stride=stride,
                metric_names=metric_names,
                topk_m=topk_m,
                topk_t=topk_t,
                device=tranad_device,
            )
            test_tr_df = tranad_window_df(
                model=model_tr,
                x_eval_std=x_test_std,
                window_len=window_len,
                stride=stride,
                metric_names=metric_names,
                topk_m=topk_m,
                topk_t=topk_t,
                device=tranad_device,
            )
            out_dir = Path(args.out_dir)
            # 保存 window scores
            p_val = out_dir / 'scores_tranad_val_vnf{vnf_id}.csv'
            p_test = out_dir / 'scores_tranad_test_vnf{vnf_id}.csv'

            val_tr_df.to_csv(p_val, index=False)
            test_tr_df.to_csv(p_test, index=False)

            print(f'Wrote: {p_val}')
            print(f'Wrote: {p_test}')

            hist_seed = val_tr_df['score'].to_list() if (warm_start and len(val_tr_df) > 0) else []
            alarms_tr = run_online_threshold(
                scores_df=test_tr_df,
                ts_series=ts_test,
                vnf_id=vnf_id,
                hist_seed=hist_seed,
                W=W,
                q=q,
                sampling_sec=sampling_sec,
                stride=stride,
            )
            all_tr.append(alarms_tr)

    if args.run in ('all', '3sigma'):
        alarms_3s = pd.concat(all_3s, ignore_index=True) if len(all_3s) else pd.DataFrame()
        p = out_dir / 'alarms_3sigma.csv'
        alarms_3s.to_csv(p, index=False)
        print(f'Wrote: {p}')

    if args.run in ('all', 'iforest'):
        alarms_if = pd.concat(all_if, ignore_index=True) if len(all_if) else pd.DataFrame()
        p = out_dir / 'alarms_iforest.csv'
        alarms_if.to_csv(p, index=False)
        print(f'Wrote: {p}')

    if args.run in ('all', 'lstm_ae'):
        alarms_la = pd.concat(all_la, ignore_index=True) if len(all_la) else pd.DataFrame()
        p = out_dir / 'alarms_lstm_ae.csv'
        alarms_la.to_csv(p, index=False)
        print(f'Wrote: {p}')

    if args.run in ('all', 'tranad'):
        alarms_tr = pd.concat(all_tr, ignore_index=True) if len(all_tr) else pd.DataFrame()
        p = out_dir / 'alarms_tranad.csv'
        alarms_tr.to_csv(p, index=False)
        print(f'Wrote: {p}')


if __name__ == '__main__':
    main()

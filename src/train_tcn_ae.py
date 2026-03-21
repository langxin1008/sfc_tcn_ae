import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models import TCNAutoEncoder
from utils import load_config, set_seeds, ensure_dir, split_mask_by_days


class WindowDataset(Dataset):
    def __init__(self, data: np.ndarray, window_len: int, stride: int):
        """data: (N, D) standardized"""
        self.data = data.astype(np.float32)
        self.L = int(window_len)
        self.stride = int(stride)
        self.ends = np.arange(self.L - 1, len(data), self.stride)

    def __len__(self) -> int:
        return len(self.ends)

    def __getitem__(self, idx: int):
        end = self.ends[idx]
        start = end - self.L + 1
        x = self.data[start:end + 1]  # (L, D)
        x = torch.from_numpy(x).transpose(0, 1)  # (D, L)
        return x


def fit_scaler(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = x.mean(axis=0)
    sigma = x.std(axis=0)
    sigma = np.where(sigma < 1e-6, 1.0, sigma)
    return mu, sigma


def apply_scaler(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return (x - mu) / sigma


def train_one_vnf(vnf_id: int, df: pd.DataFrame, cfg: Dict, out_dir: Path, device: str) -> None:
    metric_names: List[str] = cfg['metric_names']
    sampling_sec = int(cfg['sampling_sec'])
    window_len = int(cfg['window_len'])
    stride = int(cfg['window_stride'])

    # Sort by timestamp to ensure contiguous
    df = df.sort_values('timestamp')
    x_all = df[metric_names].to_numpy(dtype=np.float64)

    train_mask, val_mask, _ = split_mask_by_days(len(df), sampling_sec, cfg['train_days'], cfg['val_days'], cfg['test_days'])

    x_train = x_all[train_mask]
    if len(x_train) < window_len:
        print(f"Skip VNF {vnf_id}: training split too short ({len(x_train)} rows).")
        return
    x_val = x_all[val_mask]

    mu, sigma = fit_scaler(x_train)
    x_train_s = apply_scaler(x_train, mu, sigma)
    x_val_s = apply_scaler(x_val, mu, sigma)

    train_ds = WindowDataset(x_train_s, window_len, stride)
    val_ds = WindowDataset(x_val_s, window_len, stride)

    train_loader = DataLoader(train_ds, batch_size=int(cfg['train']['batch_size']), shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=int(cfg['train']['batch_size']), shuffle=False, drop_last=False)

    model = TCNAutoEncoder(
        channels=len(metric_names),
        hidden=int(cfg['model']['tcn_hidden']),
        levels=int(cfg['model']['tcn_levels']),
        kernel_size=int(cfg['model']['kernel_size']),
        dropout=float(cfg['model']['dropout']),
    ).to(device)

    loss_name = cfg['train']['loss']
    if loss_name == 'mse':
        loss_fn = nn.MSELoss()
    else:
        loss_fn = nn.L1Loss()

    opt = torch.optim.Adam(model.parameters(), lr=float(cfg['train']['learning_rate']), weight_decay=float(cfg['train']['weight_decay']))

    best_val = float('inf')
    best_state = None
    patience = int(cfg['train']['early_stop_patience'])
    bad = 0

    for epoch in range(1, int(cfg['train']['epochs']) + 1):
        model.train()
        tr_losses = []
        for xb in tqdm(train_loader, desc=f"VNF{vnf_id} epoch {epoch} train", leave=False):
            xb = xb.to(device)
            opt.zero_grad()
            yb, _ = model(xb)
            loss = loss_fn(yb, xb)
            loss.backward()
            opt.step()
            tr_losses.append(loss.item())

        model.eval()
        va_losses = []
        with torch.no_grad():
            for xb in tqdm(val_loader, desc=f"VNF{vnf_id} epoch {epoch} val", leave=False):
                xb = xb.to(device)
                yb, _ = model(xb)
                loss = loss_fn(yb, xb)
                va_losses.append(loss.item())

        tr = float(np.mean(tr_losses)) if tr_losses else float('nan')
        va = float(np.mean(va_losses)) if va_losses else float('nan')
        print(f"VNF {vnf_id} epoch {epoch}: train_loss={tr:.6f} val_loss={va:.6f}")

        if va < best_val:
            best_val = va
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"VNF {vnf_id}: early stopping at epoch {epoch}")
                break

    # Save artifacts
    vdir = out_dir / f"vnf_{vnf_id}"
    vdir.mkdir(parents=True, exist_ok=True)

    torch.save(best_state, vdir / "model.pt")
    np.savez(vdir / "scaler.npz", mu=mu, sigma=sigma)

    meta = {
        "vnf_id": vnf_id,
        "best_val_loss": best_val,
        "metric_names": metric_names,
        "window_len": window_len,
        "stride": stride,
        "sampling_sec": sampling_sec,
    }
    (vdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml')
    ap.add_argument('--metrics_csv', default='data/metrics.csv')
    ap.add_argument('--out_dir', default='outputs/models')
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seeds(int(cfg['seed']) + 2)

    ensure_dir(args.out_dir)
    out_dir = Path(args.out_dir)

    df = pd.read_csv(args.metrics_csv, parse_dates=['timestamp'])

    for vnf_id in range(1, int(cfg['vnf_count']) + 1):
        df_i = df[df['vnf_id'] == vnf_id].copy()

        if len(df_i) == 0:
            print(f"Skip VNF {vnf_id}: no rows found.")
            continue

        train_one_vnf(vnf_id, df_i, cfg, out_dir, args.device)

    print(f"Models saved under: {args.out_dir}")


if __name__ == '__main__':
    main()

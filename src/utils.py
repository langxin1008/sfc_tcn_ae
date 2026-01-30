import os
import random
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import yaml


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_config(path: str) -> Dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def make_time_index(days_total: int, sampling_sec: int, start: str = '2026-01-01') -> pd.DatetimeIndex:
    n = int(days_total * 86400 // sampling_sec)
    return pd.date_range(start=start, periods=n, freq=pd.Timedelta(seconds=sampling_sec))


def day_number(pos: np.ndarray, sampling_sec: int) -> np.ndarray:
    per_day = int(86400 // sampling_sec)
    return (pos // per_day) + 1


def split_mask_by_days(n_points: int, sampling_sec: int, train_days, val_days, test_days) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos = np.arange(n_points)
    d = day_number(pos, sampling_sec)
    train_mask = np.isin(d, np.array(train_days))
    val_mask = np.isin(d, np.array(val_days))
    test_mask = np.isin(d, np.array(test_days))
    return train_mask, val_mask, test_mask

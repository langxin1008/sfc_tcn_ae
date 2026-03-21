import numpy as np
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/smd/raw")
OUT_DIR = Path("data/smd/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def load_txt(path):
    return np.loadtxt(path, delimiter=",")

def main():
    train_path = RAW_DIR / "train/machine-1-1.txt"
    test_path = RAW_DIR / "test/machine-1-1.txt"
    label_path = RAW_DIR / "test_label/machine-1-1.txt"

    train = load_txt(train_path)
    test = load_txt(test_path)
    labels = load_txt(label_path)

    metric_cols = [f"metric_{i}" for i in range(test.shape[1])]
    df = pd.DataFrame(test, columns=metric_cols)

    base_time = pd.Timestamp("2024-01-01 00:00:00")
    df["timestamp"] = [base_time + pd.Timedelta(seconds=10 * i) for i in range(len(df))]
    df["vnf_id"] = 1
    df = df[["timestamp", "vnf_id"] + metric_cols]
    df.to_csv(OUT_DIR / "metrics_smd.csv", index=False)

    events = []
    start = None
    for i, v in enumerate(labels):
        if v == 1 and start is None:
            start = i
        elif v == 0 and start is not None:
            events.append((start, i - 1))
            start = None
    if start is not None:
        events.append((start, len(labels) - 1))

    rows = []
    for st, ed in events:
        rows.append({
            "vnf_id": 1,
            "start_ts": base_time + pd.Timedelta(seconds=10 * st),
            "end_ts": base_time + pd.Timedelta(seconds=10 * ed),
            "type": "SMD_anomaly",
            "affected_metrics": ""
        })

    ev = pd.DataFrame(rows, columns=["vnf_id", "start_ts", "end_ts", "type", "affected_metrics"])
    ev.to_csv(OUT_DIR / "events_smd.csv", index=False)

    print("Wrote:", OUT_DIR / "metrics_smd.csv")
    print("Wrote:", OUT_DIR / "events_smd.csv")

if __name__ == "__main__":
    main()
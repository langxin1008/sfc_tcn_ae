import numpy as np
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/smd/raw")
OUT_DIR = Path("data/smd/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MACHINES = [
    "machine-1-1",
    "machine-1-2",
    "machine-1-3",
    "machine-1-4",
    "machine-1-5",
]

def load_txt(path):
    return np.loadtxt(path, delimiter=",")

def build_events(labels, base_time, vnf_id):

    events = []
    start = None

    for i, v in enumerate(labels):
        if v == 1 and start is None:
            start = i

        elif v == 0 and start is not None:
            events.append((start, i-1))
            start = None

    if start is not None:
        events.append((start, len(labels)-1))

    rows = []

    for s,e in events:
        rows.append({
            "vnf_id": vnf_id,
            "start_ts": base_time + pd.Timedelta(seconds=10*s),
            "end_ts": base_time + pd.Timedelta(seconds=10*e),
            "type": "SMD_anomaly",
            "affected_metrics": ""
        })

    return rows


def main():

    base_time = pd.Timestamp("2024-01-01 00:00:00")

    all_rows = []
    all_events = []

    for idx, machine in enumerate(MACHINES):

        print("Processing", machine)

        train = load_txt(RAW_DIR / "train" / f"{machine}.txt")
        test = load_txt(RAW_DIR / "test" / f"{machine}.txt")
        labels = load_txt(RAW_DIR / "test_label" / f"{machine}.txt")

        metrics = np.vstack([train, test])

        metric_cols = [f"metric_{i}" for i in range(metrics.shape[1])]

        df = pd.DataFrame(metrics, columns=metric_cols)

        df["timestamp"] = [
            base_time + pd.Timedelta(seconds=10*i)
            for i in range(len(df))
        ]

        df["vnf_id"] = idx + 1

        df = df[["timestamp","vnf_id"] + metric_cols]

        all_rows.append(df)

        events = build_events(labels, base_time, idx+1)

        all_events.extend(events)

    metrics_df = pd.concat(all_rows)

    events_df = pd.DataFrame(
        all_events,
        columns=["vnf_id","start_ts","end_ts","type","affected_metrics"]
    )

    metrics_df.to_csv(OUT_DIR / "metrics_smd.csv", index=False)

    events_df.to_csv(OUT_DIR / "events_smd.csv", index=False)

    print("Saved metrics:", metrics_df.shape)
    print("Saved events:", events_df.shape)


if __name__ == "__main__":
    main()
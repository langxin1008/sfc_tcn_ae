import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from utils import load_config, set_seeds, ensure_dir, make_time_index


METRICS = ["cpu", "mem", "dio", "threads", "thr_in", "thr_out", "loss", "rtt", "rps", "latency"]


@dataclass
class Event:
    event_id: int
    vnf_id: int
    type: str
    start_idx: int
    end_idx: int
    severity: str
    affected_metrics: List[str]


def clip(a, lo, hi):
    return np.minimum(np.maximum(a, lo), hi)


def build_workload(n: int, per_day: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n, dtype=np.float64)
    # daily周期 + 二次谐波 + 噪声
    u = 0.55 + 0.25 * np.sin(2 * np.pi * t / per_day) + 0.10 * np.sin(4 * np.pi * t / per_day)
    u += rng.normal(0.0, 0.03, size=n)
    return clip(u, 0.0, 1.0)


def init_vnf_coeffs(vnf_count: int, rng: np.random.Generator) -> List[Dict]:
    coeffs = []
    for _ in range(vnf_count):
        c = {
            "alpha": rng.uniform(200, 600),
            "beta": rng.uniform(0.02, 0.08),
            "eta": rng.uniform(0.85, 1.0),
            "C0": rng.uniform(10, 25),
            "C1": rng.uniform(40, 60),
            "C2": rng.uniform(60, 120),
            "M0": rng.uniform(20, 35),
            "M1": rng.uniform(35, 50),
            "D0": rng.uniform(1, 5),
            "D1": rng.uniform(2, 10),
            "R0": rng.uniform(5, 15),
            "R1": rng.uniform(20, 60),
            "R2": rng.uniform(0.5, 2.0),
            "L0": rng.uniform(5, 15),
            "a": rng.uniform(0.8, 1.2),
            "b": rng.uniform(50, 200),
            "loss0": rng.uniform(0.0, 0.2),
            "loss1": rng.uniform(0.0, 3.0),
        }
        coeffs.append(c)
    return coeffs


def generate_normal_metrics(u: np.ndarray, coeffs: Dict, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    n = len(u)

    eps = lambda s: rng.normal(0.0, s, size=n)

    rps = coeffs["alpha"] * u * (1 + eps(0.02))
    rps = np.maximum(rps, 0.0)

    thr_in = coeffs["beta"] * rps * (1 + eps(0.02))
    thr_in = np.maximum(thr_in, 0.0)

    thr_out = coeffs["eta"] * thr_in * (1 + eps(0.02))
    thr_out = np.maximum(thr_out, 0.0)

    cpu = coeffs["C0"] + coeffs["C1"] * u + coeffs["C2"] * np.maximum(0, u - 0.7) ** 2 + eps(1.5)
    cpu = clip(cpu, 0.0, 100.0)

    mem = coeffs["M0"] + coeffs["M1"] * u + eps(1.0)
    mem = clip(mem, 0.0, 100.0)

    dio = coeffs["D0"] + coeffs["D1"] * u + eps(0.5)
    dio = np.maximum(dio, 0.0)

    threads = 50 + 80 * u + eps(2.0)
    threads = np.maximum(threads, 1.0)

    rtt = coeffs["R0"] + coeffs["R1"] * np.maximum(0, u - 0.65) + coeffs["R2"] * np.maximum(0, cpu - 80)
    rtt = np.maximum(rtt + eps(0.8), 0.0)

    latency = coeffs["L0"] + coeffs["a"] * rtt + coeffs["b"] * np.maximum(0, u - 0.75) ** 2 + eps(1.0)
    latency = np.maximum(latency, 0.0)

    loss = coeffs["loss0"] + coeffs["loss1"] * np.maximum(0, u - 0.8) + eps(0.05)
    loss = clip(loss, 0.0, 20.0)  # percent

    return {
        "cpu": cpu,
        "mem": mem,
        "dio": dio,
        "threads": threads,
        "thr_in": thr_in,
        "thr_out": thr_out,
        "loss": loss,
        "rtt": rtt,
        "rps": rps,
        "latency": latency,
    }


def apply_cross_vnf_coupling(all_metrics: List[Dict[str, np.ndarray]], gamma: float = 0.18) -> None:
    # downstream RTT/latency influenced by upstream
    for i in range(1, len(all_metrics)):
        all_metrics[i]["rtt"] = all_metrics[i]["rtt"] + gamma * all_metrics[i - 1]["rtt"]
        all_metrics[i]["latency"] = all_metrics[i]["latency"] + gamma * all_metrics[i - 1]["latency"]


def severity_sample(rng: np.random.Generator) -> str:
    r = rng.random()
    if r < 0.3:
        return "mild"
    if r < 0.8:
        return "moderate"
    return "severe"


def pick_start_times(per_day: int, n_events: int, min_gap: int, rng: np.random.Generator) -> List[int]:
    # greedy sampling of start positions within a day, enforcing min gap
    starts = []
    attempts = 0
    while len(starts) < n_events and attempts < n_events * 200:
        s = int(rng.integers(0, per_day))
        if all(abs(s - x) >= min_gap for x in starts):
            starts.append(s)
        attempts += 1
    starts.sort()
    return starts


def inject_events(metrics: List[Dict[str, np.ndarray]], sampling_sec: int, test_day_indices: List[int], rng: np.random.Generator) -> Tuple[List[Event], List[Dict[str, np.ndarray]]]:
    # Daily injection plan (per test day)
    plan = {
        # "A1": 18,
        # "A2": 35,
        # "A3": 22,
        # "A4": 28,
        # "A5": 12,
        "A1": 2,    # 漂移
        "A2": 6,    # 短尖峰
        "A3": 12,   # 拥塞/丢包
        "A4": 3,    # 服务崩塌
        "A5": 3,    # 噪声/抖动
    }

    per_day = int(86400 // sampling_sec)
    events: List[Event] = []
    event_id = 0

    for day in test_day_indices:
        base = (day - 1) * per_day

        # Reserve timeline with a coarse minimum gap for each type
        starts_by_type = {
            "A1": pick_start_times(per_day, plan["A1"], min_gap=6 * 60 * 60 // sampling_sec, rng=rng),
            "A2": pick_start_times(per_day, plan["A2"], min_gap=25 * 60 // sampling_sec, rng=rng),
            "A3": pick_start_times(per_day, plan["A3"], min_gap=45 * 60 // sampling_sec, rng=rng),
            "A4": pick_start_times(per_day, plan["A4"], min_gap=3 * 60 * 60 // sampling_sec, rng=rng),
            "A5": pick_start_times(per_day, plan["A5"], min_gap=2* 60 * 60 // sampling_sec, rng=rng),

        }

        for typ, starts in starts_by_type.items():
            for s0 in starts:
                vnf_id = int(rng.integers(1, len(metrics) + 1))
                sev = severity_sample(rng)
                start_idx = base + s0

                # duration in points
                if typ == "A1":
                    dur_min = rng.integers(30, 181)
                    end_idx = start_idx + int(dur_min * 60 // sampling_sec)
                    affected = ["cpu", "mem"]
                    # slopes (% per min)
                    cpu_slope = float(rng.uniform(0.1, 0.8))
                    mem_slope = float(rng.uniform(0.05, 0.5))
                    if sev == "mild":
                        cpu_slope *= 0.6
                        mem_slope *= 0.6
                    elif sev == "severe":
                        cpu_slope *= 1.2
                        mem_slope *= 1.2

                    idx = np.arange(start_idx, min(end_idx, len(metrics[0]["cpu"])))
                    minutes = (idx - start_idx) * sampling_sec / 60.0
                    m = metrics[vnf_id - 1]
                    m["cpu"][idx] = clip(m["cpu"][idx] + cpu_slope * minutes, 0.0, 100.0)
                    m["mem"][idx] = clip(m["mem"][idx] + mem_slope * minutes, 0.0, 100.0)
                    # optional coupling: cpu>85 -> latency upshift
                    mask = m["cpu"][idx] > 85.0
                    if mask.any():
                        m["latency"][idx[mask]] += rng.uniform(5, 30)

                elif typ == "A2":
                    dur_min = rng.integers(3, 13)
                    # dur_min = rng.integers(15, 31)
                    end_idx = start_idx + int(dur_min * 60 // sampling_sec)
                    affected = ["rtt", "latency"]
                    # spike factors
                    rtt_fac = rng.uniform(0.2, 3.0)
                    lat_fac = rng.uniform(0.3, 4.0)
                    if sev == "mild":
                        rtt_fac *= 0.6
                        lat_fac *= 0.6
                    elif sev == "severe":
                        rtt_fac *= 1.2
                        lat_fac *= 1.2

                    idx = np.arange(start_idx, min(end_idx, len(metrics[0]["rtt"])))
                    # triangular spike
                    L = len(idx)
                    if L > 0:
                        mid = int(L * rng.uniform(0.2, 0.8))
                        up = np.linspace(0, 1, max(mid, 1), endpoint=False)
                        down = np.linspace(1, 0, L - len(up))
                        shape = np.concatenate([up, down])
                        m = metrics[vnf_id - 1]
                        m["rtt"][idx] *= (1.0 + rtt_fac * shape)
                        m["latency"][idx] *= (1.0 + lat_fac * shape)

                elif typ == "A3":
                    dur_min = rng.integers(10, 31)
                    end_idx = start_idx + int(dur_min * 60 // sampling_sec)
                    affected = ["loss", "thr_in", "thr_out", "rtt"]
                    loss_step = rng.uniform(0.5, 8.0)
                    thr_drop = rng.uniform(0.10, 0.60)
                    rtt_up = rng.uniform(0.10, 0.80)
                    if sev == "mild":
                        loss_step *= 0.6
                        thr_drop *= 0.6
                        rtt_up *= 0.6
                    elif sev == "severe":
                        loss_step *= 1.2
                        thr_drop *= 1.2
                        rtt_up *= 1.2

                    idx = np.arange(start_idx, min(end_idx, len(metrics[0]["loss"])))
                    m = metrics[vnf_id - 1]
                    m["loss"][idx] = clip(m["loss"][idx] + loss_step, 0.0, 20.0)
                    m["thr_in"][idx] *= (1.0 - thr_drop)
                    m["thr_out"][idx] *= (1.0 - thr_drop)
                    m["rtt"][idx] *= (1.0 + rtt_up)

                elif typ == "A4":
                    # dur_min = rng.uniform(0.5, 5.0)
                    dur_min = rng.uniform(5, 21)
                    end_idx = start_idx + int(dur_min * 60 // sampling_sec)
                    affected = ["rps", "thr_in", "thr_out"]
                    rps_drop = rng.uniform(0.80, 1.00)
                    thr_drop = rng.uniform(0.70, 1.00)
                    if sev == "mild":
                        rps_drop *= 0.8
                        thr_drop *= 0.8
                    elif sev == "severe":
                        rps_drop = min(1.0, rps_drop * 1.1)
                        thr_drop = min(1.0, thr_drop * 1.1)

                    idx = np.arange(start_idx, min(end_idx, len(metrics[0]["rps"])))
                    m = metrics[vnf_id - 1]
                    m["rps"][idx] *= (1.0 - rps_drop)
                    m["thr_in"][idx] *= (1.0 - thr_drop)
                    m["thr_out"][idx] *= (1.0 - thr_drop)
                    # recovery spikes on latency
                    rec_end = min(end_idx + int(3 * 60 // sampling_sec), len(m["latency"]))
                    rec_idx = np.arange(end_idx, rec_end)
                    if len(rec_idx) > 0:
                        n_spikes = int(rng.integers(1, 4))
                        for _ in range(n_spikes):
                            p = int(rng.integers(0, len(rec_idx)))
                            width = int(rng.integers(1, max(2, len(rec_idx) // 5)))
                            spike = np.exp(-((np.arange(len(rec_idx)) - p) ** 2) / (2 * width ** 2))
                            m["latency"][rec_idx] *= (1.0 + rng.uniform(0.5, 2.0) * spike)

                elif typ == "A5":
                    # dur_min = rng.integers(60, 361)
                    dur_min = rng.integers(15, 61)
                    end_idx = start_idx + int(dur_min * 60 // sampling_sec)
                    affected = ["latency"]
                    lat_shift = rng.uniform(0.05, 0.25)
                    rtt_shift = rng.uniform(0.03, 0.15)
                    noise_increase = rng.uniform(0.10, 0.50)
                    if sev == "mild":
                        lat_shift *= 0.6
                        rtt_shift *= 0.6
                        noise_increase *= 0.6
                    elif sev == "severe":
                        lat_shift *= 1.2
                        rtt_shift *= 1.2
                        noise_increase *= 1.2

                    idx = np.arange(start_idx, min(end_idx, len(metrics[0]["latency"])))
                    m = metrics[vnf_id - 1]
                    m["latency"][idx] *= (1.0 + lat_shift)
                    m["rtt"][idx] *= (1.0 + rtt_shift)
                    # increase noise
                    m["latency"][idx] += rng.normal(0.0, np.std(m["latency"][idx]) * noise_increase, size=len(idx))

                else:
                    continue

                end_idx = min(end_idx, len(metrics[0]["cpu"]))
                if end_idx <= start_idx:
                    continue

                events.append(Event(
                    event_id=event_id,
                    vnf_id=vnf_id,
                    type=typ,
                    start_idx=start_idx,
                    end_idx=end_idx,
                    severity=sev,
                    affected_metrics=affected,
                ))
                event_id += 1

    return events, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml')
    ap.add_argument('--out_dir', default='data')
    args = ap.parse_args()

    cfg = load_config(args.config)
    ensure_dir(args.out_dir)

    seed = int(cfg['seed'])
    set_seeds(seed)

    sampling_sec = int(cfg['sampling_sec'])
    days_total = int(cfg['days_total'])
    vnf_count = int(cfg['vnf_count'])

    rng = np.random.default_rng(seed)

    time_index = make_time_index(days_total, sampling_sec)
    n = len(time_index)
    per_day = int(86400 // sampling_sec)

    u = build_workload(n, per_day, rng)
    coeffs = init_vnf_coeffs(vnf_count, rng)

    all_metrics = []
    for i in range(vnf_count):
        m = generate_normal_metrics(u, coeffs[i], rng)
        all_metrics.append(m)

    apply_cross_vnf_coupling(all_metrics, gamma=0.18)

    # Inject anomalies into test days
    test_days = cfg['test_days']
    events, all_metrics = inject_events(all_metrics, sampling_sec, test_day_indices=test_days, rng=np.random.default_rng(seed + 1))

    # Save metrics.csv (long format)
    rows = []
    for vnf_id in range(1, vnf_count + 1):
        m = all_metrics[vnf_id - 1]
        df = pd.DataFrame({
            'timestamp': time_index,
            'vnf_id': vnf_id,
            **{k: m[k] for k in METRICS}
        })
        rows.append(df)

    metrics_df = pd.concat(rows, ignore_index=True)
    metrics_path = f"{args.out_dir}/metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    # Save events.csv
    events_df = pd.DataFrame([{
        'event_id': e.event_id,
        'vnf_id': e.vnf_id,
        'type': e.type,
        'start_ts': time_index[e.start_idx],
        'end_ts': time_index[e.end_idx - 1],
        'severity': e.severity,
        'affected_metrics': '|'.join(e.affected_metrics),
    } for e in events])
    events_path = f"{args.out_dir}/events.csv"
    events_df.to_csv(events_path, index=False)

    print(f"Wrote: {metrics_path}")
    print(f"Wrote: {events_path}")


if __name__ == '__main__':
    main()

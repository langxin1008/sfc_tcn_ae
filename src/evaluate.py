import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from utils import load_config


def parse_metrics_str(s: str) -> List[str]:
    if not isinstance(s, str) or len(s) == 0:
        return []
    return [x for x in s.split('|') if x]


def build_event_index(events_df: pd.DataFrame) -> Dict[int, List[Tuple[pd.Timestamp, pd.Timestamp, str, List[str]]]]:
    idx: Dict[int, List[Tuple[pd.Timestamp, pd.Timestamp, str, List[str]]]] = {}
    for _, r in events_df.iterrows():
        v = int(r['vnf_id'])
        idx.setdefault(v, []).append((r['start_ts'], r['end_ts'], str(r['type']), parse_metrics_str(str(r['affected_metrics']))))
    # sort by start time
    for v in idx:
        idx[v].sort(key=lambda x: x[0])
    return idx


@dataclass(frozen=True)
class GTEvent:
    event_id: int
    vnf_id: int
    start_ts: pd.Timestamp
    end_ts: pd.Timestamp
    typ: str
    metrics: List[str]


@dataclass
class AlarmEpisode:
    vnf_id: int
    start_ts: pd.Timestamp
    end_ts: pd.Timestamp
    first_alarm_row: pd.Series
    rows: List[pd.Series]


def build_gt_events(events_df: pd.DataFrame) -> List[GTEvent]:
    events: List[GTEvent] = []
    for i, r in events_df.reset_index(drop=True).iterrows():
        events.append(
            GTEvent(
                event_id=int(i),
                vnf_id=int(r['vnf_id']),
                start_ts=r['start_ts'],
                end_ts=r['end_ts'],
                typ=str(r['type']),
                metrics=parse_metrics_str(str(r.get('affected_metrics', ''))),
            )
        )
    # stable ordering: vnf_id, start_ts
    events.sort(key=lambda e: (e.vnf_id, e.start_ts))
    return events


def build_alarm_episodes(
    alarms_df: pd.DataFrame,
    merge_gap_sec: int,
) -> List[AlarmEpisode]:
    """Group consecutive alarm==1 rows into episodes per VNF.

    An episode is merged if consecutive alarm timestamps are within merge_gap_sec.
    """
    episodes: List[AlarmEpisode] = []

    df = alarms_df.copy()
    df = df[df['alarm'].astype(int) == 1]
    if df.empty:
        return episodes

    df = df.sort_values(['vnf_id', 'timestamp'])
    for vnf_id, g in df.groupby('vnf_id'):
        rows = [row for _, row in g.iterrows()]
        if not rows:
            continue
        cur_rows: List[pd.Series] = [rows[0]]
        cur_start = pd.Timestamp(rows[0]['timestamp'])
        cur_end = pd.Timestamp(rows[0]['timestamp'])

        for r in rows[1:]:
            ts = pd.Timestamp(r['timestamp'])
            gap = (ts - cur_end).total_seconds()
            if gap <= merge_gap_sec:
                cur_rows.append(r)
                cur_end = ts
            else:
                episodes.append(
                    AlarmEpisode(
                        vnf_id=int(vnf_id),
                        start_ts=cur_start,
                        end_ts=cur_end,
                        first_alarm_row=cur_rows[0],
                        rows=cur_rows,
                    )
                )
                cur_rows = [r]
                cur_start = ts
                cur_end = ts

        episodes.append(
            AlarmEpisode(
                vnf_id=int(vnf_id),
                start_ts=cur_start,
                end_ts=cur_end,
                first_alarm_row=cur_rows[0],
                rows=cur_rows,
            )
        )

    episodes.sort(key=lambda ep: (ep.vnf_id, ep.start_ts))
    return episodes


def overlaps_interval(
    a_start: pd.Timestamp,
    a_end: pd.Timestamp,
    b_start: pd.Timestamp,
    b_end: pd.Timestamp,
) -> bool:
    return not (a_end < b_start or b_end < a_start)


def evaluate_event_based(
    alarms_df: pd.DataFrame,
    gt_events: List[GTEvent],
    merge_gap_sec: int,
    early_tol_sec: int,
    late_tol_sec: int,
) -> Dict[str, object]:
    """Event-based evaluation.

    1) Merge alarm points into alarm episodes.
    2) Greedy 1-to-1 matching: each GT event matches the earliest overlapping episode (same vnf_id)
       within [start-early_tol, end+late_tol]. Each episode can match at most one GT event.
    """

    episodes = build_alarm_episodes(alarms_df, merge_gap_sec=merge_gap_sec)

    # index episodes per VNF
    eps_by_v: Dict[int, List[AlarmEpisode]] = {}
    for ep in episodes:
        eps_by_v.setdefault(ep.vnf_id, []).append(ep)

    used_episode = set()  # id(ep)
    matched_event_ids: List[int] = []
    matched_episode_ids: List[int] = []
    delays_sec: List[float] = []

    unmatched_events: List[Dict[str, object]] = []

    hit_list: List[float] = []
    hit_by_type: Dict[str, List[float]] = {}
    recall_by_type: Dict[str, List[int]] = {}  # store 1/0 per GT event

    for ev in gt_events:
        typ = ev.typ
        recall_by_type.setdefault(typ, [])

        win_start = ev.start_ts - pd.Timedelta(seconds=int(early_tol_sec))
        win_end = ev.end_ts + pd.Timedelta(seconds=int(late_tol_sec))

        cand = None
        for ep in eps_by_v.get(ev.vnf_id, []):
            if id(ep) in used_episode:
                continue
            if overlaps_interval(ep.start_ts, ep.end_ts, win_start, win_end):
                cand = ep
                break

        if cand is None:
            recall_by_type[typ].append(0)
            unmatched_events.append({
                "event_id": int(ev.event_id),
                "type": str(ev.typ),
                "vnf_id": int(ev.vnf_id),
                "start_ts": str(ev.start_ts),
                "end_ts": str(ev.end_ts),
            })
            continue

        used_episode.add(id(cand))
        matched_event_ids.append(ev.event_id)
        matched_episode_ids.append(id(cand))
        recall_by_type[typ].append(1)

        # detection delay: time from event start to first alarm time
        first_alarm_ts = pd.Timestamp(cand.first_alarm_row['timestamp'])
        # delays_sec.append((first_alarm_ts - ev.start_ts).total_seconds())
        raw_delay = (first_alarm_ts - ev.start_ts).total_seconds()
        delays_sec.append(max(0.0, raw_delay))

        # explainability hit@k for the matched event (use first alarm in episode)
        topk = parse_metrics_str(str(cand.first_alarm_row.get('topk_metrics', '')))
        if len(ev.metrics) > 0 and len(topk) > 0:
            h = len(set(topk) & set(ev.metrics)) / float(len(set(ev.metrics)))
            hit_list.append(h)
            hit_by_type.setdefault(typ, []).append(h)

    total_events = len(gt_events)
    total_episodes = len(episodes)
    matched_events = len(matched_event_ids)
    matched_episodes = len(matched_episode_ids)

    rec = (matched_events / float(total_events)) if total_events > 0 else 0.0
    prec = (matched_episodes / float(total_episodes)) if total_episodes > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    delay_mean = float(np.mean(delays_sec)) if len(delays_sec) else None
    delay_median = float(np.median(delays_sec)) if len(delays_sec) else None

    hit_mean = float(np.mean(hit_list)) if len(hit_list) else None

    recall_type_summary = {
        typ: {
            'recall': float(np.mean(v)) if len(v) else 0.0,
            'n': int(len(v)),
        }
        for typ, v in recall_by_type.items()
    }

    return {
        'total_events': total_events,
        'total_alarm_episodes': total_episodes,
        'matched_events': matched_events,
        'matched_alarm_episodes': matched_episodes,
        'event_precision': float(prec),
        'event_recall': float(rec),
        'event_f1': float(f1),
        'delay_mean_sec': delay_mean,
        'delay_median_sec': delay_median,
        'hit_mean': hit_mean,
        'hit_by_type': hit_by_type,
        'recall_by_type': recall_type_summary,
        'unmatched_count': int(len(unmatched_events)),
        'unmatched_events': unmatched_events,
    }


def label_timestamp(ts: pd.Timestamp, vnf_id: int, event_index) -> Tuple[int, List[Tuple[str, List[str]]]]:
    """Return label 1/0 and overlapping events info."""
    overlaps = []
    for (s, e, typ, metrics) in event_index.get(vnf_id, []):
        if s <= ts <= e:
            overlaps.append((typ, metrics))
    return (1 if overlaps else 0), overlaps


def best_hit(topk: List[str], overlaps: List[Tuple[str, List[str]]]) -> float:
    if not overlaps:
        return float('nan')
    topk_set = set(topk)
    best = 0.0
    for _, m in overlaps:
        mset = set(m)
        if len(mset) == 0:
            continue
        hit = len(topk_set & mset) / float(len(mset))
        best = max(best, hit)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml')
    ap.add_argument('--alarms_csv', default='outputs/alarms.csv')
    ap.add_argument('--events_csv', default='data/events.csv')
    ap.add_argument('--event_eval', action='store_true', help='Also print event-based metrics')
    ap.add_argument('--merge_gap_sec', type=int, default=None, help='Merge gap for alarm episodes (seconds)')
    ap.add_argument('--early_tol_sec', type=int, default=0, help='Early tolerance for event matching (seconds)')
    ap.add_argument('--late_tol_sec', type=int, default=None, help='Late tolerance for event matching (seconds)')
    args = ap.parse_args()

    cfg = load_config(args.config)

    alarms = pd.read_csv(args.alarms_csv, parse_dates=['timestamp'])
    events = pd.read_csv(args.events_csv, parse_dates=['start_ts', 'end_ts'])

    event_index = build_event_index(events)

    y_true = []
    y_pred = []
    y_score = []
    hit_list = []
    hit_by_type: Dict[str, List[float]] = {}

    for _, row in alarms.iterrows():
        ts = row['timestamp']
        v = int(row['vnf_id'])
        alarm = int(row['alarm'])
        score = float(row['score'])
        topk = parse_metrics_str(str(row.get('topk_metrics', '')))

        label, overlaps = label_timestamp(ts, v, event_index)
        y_true.append(label)
        y_pred.append(alarm)
        y_score.append(score)

        if alarm == 1 and overlaps:
            h = best_hit(topk, overlaps)
            if not np.isnan(h):
                hit_list.append(h)
                # assign to each overlapped type (or just first)
                for typ, _m in overlaps:
                    hit_by_type.setdefault(typ, []).append(h)

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_score = np.asarray(y_score)

    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    auc = None
    if len(np.unique(y_true)) == 2:
        auc = float(roc_auc_score(y_true, y_score))

    hit_mean = float(np.nanmean(hit_list)) if len(hit_list) > 0 else None

    print('=== Detection Metrics (alarms at window-end timestamps) ===')
    print(f'Precision: {p:.4f}')
    print(f'Recall:    {r:.4f}')
    print(f'F1:        {f1:.4f}')
    if auc is not None:
        print(f'AUC:       {auc:.4f}')
    else:
        print('AUC:       N/A (single-class ground truth)')

    print('\n=== Explainability (Hit@K, averaged over true-positive alarms) ===')
    if hit_mean is None:
        print('Hit@K:     N/A (no true-positive alarms)')
    else:
        print(f'Hit@K:     {hit_mean:.4f}')
        for typ in sorted(hit_by_type.keys()):
            print(f'  {typ}: {float(np.mean(hit_by_type[typ])):.4f} (n={len(hit_by_type[typ])})')

    # ---------------- Event-based evaluation (recommended for event/interval GT) ----------------
    if args.event_eval:
        sampling_sec = int(cfg.get('sampling_sec', 10))
        stride = int(cfg.get('window_stride', 1))
        wlen = int(cfg.get('window_len', 60))

        # sensible defaults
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

        print('\n=== Event-based Metrics (GT is event intervals; alarms are merged into episodes) ===')
        print(f"Total GT events:        {evm['total_events']}")
        print(f"Total alarm episodes:   {evm['total_alarm_episodes']}")
        print(f"Matched GT events:      {evm['matched_events']}")
        print(f"Matched alarm episodes: {evm['matched_alarm_episodes']}")
        print(f"Event Precision:        {evm['event_precision']:.4f}")
        print(f"Event Recall:           {evm['event_recall']:.4f}")
        print(f"Event F1:               {evm['event_f1']:.4f}")
        if evm['delay_mean_sec'] is not None:
            print(f"Delay mean (sec):       {evm['delay_mean_sec']:.1f}")
            print(f"Delay median (sec):     {evm['delay_median_sec']:.1f}")
        else:
            print('Delay mean/median:      N/A (no matched events)')

        if evm['hit_mean'] is None:
            print('Event Hit@K:            N/A (no matched events or no metrics)')
        else:
            print(f"Event Hit@K:            {evm['hit_mean']:.4f}")
            hit_by_t = evm['hit_by_type']
            for typ in sorted(hit_by_t.keys()):
                print(f"  {typ}: {float(np.mean(hit_by_t[typ])):.4f} (n={len(hit_by_t[typ])})")

        print('\n--- Event Recall by Type (GT event-wise) ---')
        for typ in sorted(evm['recall_by_type'].keys()):
            rr = evm['recall_by_type'][typ]
            print(f"  {typ}: {rr['recall']:.4f} (n={rr['n']})")


if __name__ == '__main__':
    main()

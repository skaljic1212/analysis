"""Score the pipeline against hand-labelled ground truth.

Without ground truth every number the pipeline prints is self-reported.
Label 2-3 clips once (CVAT -> export "MOT 1.1" for players; the ball with
tools/label_ball.py; events as a CSV), then after every change run:

    python tools/evaluate.py --pred output_videos \
        --gt-players gt/08fd33_4/players_mot.txt \
        --gt-ball gt/08fd33_4/ball.csv \
        --gt-events gt/08fd33_4/events.csv

Formats
  players (MOT):  frame(1-based),id,x,y,w,h,...   one row per box
  ball CSV:       frame,x,y        (x,y empty = ball not visible)
  events CSV:     frame,category[,player]   e.g. 136,Long pass,6
                  categories as in the Events sheet: Short pass, Long pass,
                  Through ball, Failed pass, Challenge, Dribble, Link up,
                  Close control

Tracking metrics (MOTA, IDF1, ID switches) need `pip install motmetrics`.
"""

import argparse
import csv
import os

import numpy as np


# ------------------------------------------------------------------ tracking
def read_mot(path):
    by_frame = {}
    with open(path) as f:
        for row in csv.reader(f):
            if not row or row[0].startswith('#'):
                continue
            fr, tid = int(float(row[0])), int(float(row[1]))
            x, y, w, h = map(float, row[2:6])
            by_frame.setdefault(fr, []).append((tid, [x, y, w, h]))
    return by_frame


def eval_tracking(gt_path, pred_path, iou_min=0.5):
    try:
        import motmetrics as mm
    except ImportError:
        return {"error": "pip install motmetrics for tracking metrics"}
    gt, pr = read_mot(gt_path), read_mot(pred_path)
    acc = mm.MOTAccumulator(auto_id=True)
    for fr in sorted(set(gt) | set(pr)):
        g, p = gt.get(fr, []), pr.get(fr, [])
        dist = mm.distances.iou_matrix([b for _, b in g], [b for _, b in p],
                                       max_iou=1 - iou_min)
        acc.update([i for i, _ in g], [i for i, _ in p], dist)
    mh = mm.metrics.create()
    s = mh.compute(acc, metrics=['mota', 'idf1', 'num_switches',
                                 'num_fragmentations', 'precision', 'recall',
                                 'num_unique_objects'], name='all')
    return {k: round(float(v), 4) for k, v in s.loc['all'].items()}


# ---------------------------------------------------------------------- ball
def read_ball(path, pred=False):
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            fr = int(row['frame'])
            if pred and (row.get('lost') == '1'):
                out[fr] = None
                continue
            if row.get('x') in ('', None):
                out[fr] = None
            else:
                out[fr] = (float(row['x']), float(row['y']))
    return out


def eval_ball(gt_path, pred_path, radius=15.0):
    gt, pr = read_ball(gt_path), read_ball(pred_path, pred=True)
    tp = fp = fn = tn = 0
    errs = []
    for fr, g in gt.items():
        p = pr.get(fr)
        if g is None and p is None:
            tn += 1
        elif g is None:
            fp += 1
        elif p is None:
            fn += 1
        else:
            e = float(np.hypot(g[0] - p[0], g[1] - p[1]))
            errs.append(e)
            if e <= radius:
                tp += 1
            else:
                fp += 1
                fn += 1
    visible = sum(1 for g in gt.values() if g is not None)
    return {
        "frames_labelled": len(gt), "ball_visible": visible,
        f"recall@{radius:.0f}px": round(tp / max(1, visible), 4),
        "precision": round(tp / max(1, tp + fp), 4),
        "median_error_px": round(float(np.median(errs)), 1) if errs else None,
        "false_ball_when_invisible": fp - (len(errs) - tp),
    }


# -------------------------------------------------------------------- events
def read_events(path, pred=False):
    out = []
    with open(path) as f:
        for row in csv.DictReader(f):
            fr = int(row['Frame'] if pred else row['frame'])
            cat = row['Category'] if pred else row['category']
            out.append((fr, cat.strip().lower()))
    return out


def eval_events(gt_path, pred_path, tol=12):
    gt, pr = read_events(gt_path), read_events(pred_path, pred=True)
    used = set()
    per_cat = {}
    for fr, cat in gt:
        c = per_cat.setdefault(cat, {"tp": 0, "fn": 0, "fp": 0})
        match = next((j for j, (pf, pc) in enumerate(pr)
                      if j not in used and pc == cat and abs(pf - fr) <= tol), None)
        if match is None:
            c["fn"] += 1
        else:
            used.add(match)
            c["tp"] += 1
    for j, (pf, pc) in enumerate(pr):
        if j not in used:
            per_cat.setdefault(pc, {"tp": 0, "fn": 0, "fp": 0})["fp"] += 1
    total = {k: sum(c[k] for c in per_cat.values()) for k in ("tp", "fp", "fn")}
    for c in list(per_cat.values()) + [total]:
        c["precision"] = round(c["tp"] / max(1, c["tp"] + c["fp"]), 3)
        c["recall"] = round(c["tp"] / max(1, c["tp"] + c["fn"]), 3)
    return {"overall": total, "per_category": per_cat}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', default='output_videos')
    ap.add_argument('--gt-players')
    ap.add_argument('--gt-ball')
    ap.add_argument('--gt-events')
    ap.add_argument('--event-tolerance', type=int, default=12,
                    help='frames (default 12 ≈ 0.5 s @ 25 fps)')
    a = ap.parse_args()
    if a.gt_players:
        print("Tracking:", eval_tracking(a.gt_players,
                                         os.path.join(a.pred, 'players_mot.txt')))
    if a.gt_ball:
        print("Ball:", eval_ball(a.gt_ball, os.path.join(a.pred, 'ball.csv')))
    if a.gt_events:
        print("Events:", eval_events(
            a.gt_events, os.path.join(a.pred, 'player_ratings_events.csv'),
            tol=a.event_tolerance))


if __name__ == '__main__':
    main()

"""
Stage 3 — movement metrics per player.

Uses pitch positions in meters from the geometry layer (camera motion,
zoom and calibration already accounted for). Positions are smoothed before
differentiating, and physically impossible steps (tracker glitches) are
dropped rather than counted as distance.
"""

import numpy as np
import pandas as pd

from . import config


def _position_series(player_tracks, pid):
    """(frames, xy array in meters) for one player."""
    fns, pts = [], []
    for fn, frame in enumerate(player_tracks):
        info = frame.get(pid)
        if info is None:
            continue
        p = info.get('position_transformed')
        fns.append(fn)
        pts.append(p if p is not None else (np.nan, np.nan))
    return np.array(fns), np.array(pts, dtype=float).reshape(-1, 2)


def movement_metrics(player_tracks, pid, fps=25):
    """{'distance_m', 'sprints', 'avg_x', 'avg_y', 'frames'} for one player."""
    fns, xy = _position_series(player_tracks, pid)
    out = {'distance_m': 0.0, 'sprints': 0, 'avg_x': np.nan, 'avg_y': np.nan,
           'frames': len(fns)}
    if len(fns) < 5:
        return out

    df = pd.DataFrame(xy, columns=['x', 'y'])
    df = df.interpolate(limit_area='inside')
    df = df.rolling(config.frames(config.SMOOTH_WINDOW_S, fps), center=True,
                    min_periods=1).mean()

    out['avg_x'] = float(np.nanmean(df['x']))
    out['avg_y'] = float(np.nanmean(df['y']))

    # Per-step speed; only count steps between consecutive frames
    x, y = df['x'].to_numpy(), df['y'].to_numpy()
    step = np.hypot(np.diff(x), np.diff(y))
    consecutive = np.diff(fns) == 1
    v = step * fps
    ok = consecutive & np.isfinite(step) & (v <= config.MAX_PLAYER_SPEED_MS)
    speeds = np.zeros(len(fns))
    speeds[1:][ok] = v[ok]
    dist = float(step[ok].sum())
    out['distance_m'] = round(dist, 1)

    # Sprints: speed above threshold sustained for SPRINT_MIN_SECONDS
    thr = config.SPRINT_SPEED_KMH / 3.6
    need = max(2, int(config.SPRINT_MIN_SECONDS * fps))
    win = max(1, int(config.SPEED_WINDOW_SECONDS * fps))
    smooth_v = pd.Series(speeds).rolling(win, center=True, min_periods=1).mean()
    above = (smooth_v > thr).to_numpy()
    sprints, run = 0, 0
    for a in above:
        run = run + 1 if a else 0
        if run == need:
            sprints += 1
    out['sprints'] = sprints
    return out

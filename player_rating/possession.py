"""
Stage 1 — smoothed per-frame ball possession.

Raw nearest-player assignment flickers when two players are close to the
ball. Hysteresis fixes it: the current holder keeps possession until a
challenger is nearest for MIN_POSSESSION_S, and possession only becomes
vacant after the ball is away from everyone for POSSESSION_LOSS_S.

Distances are pitch meters between the ball's ground point and each
player's feet. A ball in the air projects far from everyone on the ground
plane, so a lofted ball passing over a player is not "at his feet" the way
it was with screen-pixel distances. A 'lost' ball (long detection gap) is
nobody's.
"""

import numpy as np

from . import config


def ball_pitch_pos(ball_frame):
    """Ball ground position in pitch meters, or None if unknown/lost."""
    b = ball_frame.get(1)
    if not b or b.get('lost') or b.get('position_transformed') is None:
        return None
    return b['position_transformed']


def player_pitch_pos(info):
    return info.get('position_transformed')


def nearest_player(player_frame, ball_pos, max_dist=None, teams=(1, 2),
                   exclude=None):
    """(pid, dist_m) of the nearest field player within max_dist, or (None, inf)."""
    best_pid, best_d = None, max_dist or config.MAX_BALL_DISTANCE_M
    found = False
    for pid, info in player_frame.items():
        if info.get('team') not in teams or pid == exclude:
            continue  # referees never hold possession
        p = player_pitch_pos(info)
        if p is None:
            continue
        d = float(np.hypot(p[0] - ball_pos[0], p[1] - ball_pos[1]))
        if d < best_d:
            best_pid, best_d, found = pid, d, True
    return (best_pid, best_d) if found else (None, float('inf'))


def compute_possession(player_tracks, ball_tracks, fps=25):
    """Per-frame possession holder (track_id or None), smoothed."""
    n = len(player_tracks)
    raw = []
    for fn in range(n):
        ball_pos = ball_pitch_pos(ball_tracks[fn]) if fn < len(ball_tracks) else None
        raw.append(nearest_player(player_tracks[fn], ball_pos)[0]
                   if ball_pos is not None else None)

    loss_frames = config.frames(config.POSSESSION_LOSS_S, fps)
    take_free = config.frames(config.FREE_BALL_TAKE_S, fps)
    take_contested = config.frames(config.MIN_POSSESSION_S, fps)

    possession = [None] * n
    holder = None
    cand, cand_streak = None, 0
    none_streak = 0

    for fn, pid in enumerate(raw):
        if pid is None:
            none_streak += 1
            cand, cand_streak = None, 0
            if none_streak >= loss_frames:
                holder = None
        else:
            none_streak = 0
            if pid == holder:
                cand, cand_streak = None, 0
            else:
                if pid == cand:
                    cand_streak += 1
                else:
                    cand, cand_streak = pid, 1
                needed = take_free if holder is None else take_contested
                if cand_streak >= needed:
                    holder = pid
                    cand, cand_streak = None, 0
        possession[fn] = holder

    return possession


def team_possession(player_tracks, possession):
    """Per-frame team in possession: 1, 2, or 0 when nobody has the ball."""
    out = []
    for fn, pid in enumerate(possession):
        team = 0
        if pid is not None:
            info = player_tracks[fn].get(pid)
            team = info.get('team', 0) if info else 0
        out.append(team if team in (1, 2) else 0)
    return out


def possession_segments(possession):
    """[(pid, start_frame, end_frame)] for every continuous holding spell."""
    segments = []
    start = None
    for fn, pid in enumerate(possession):
        if start is None or possession[start] != pid:
            if start is not None and possession[start] is not None:
                segments.append((possession[start], start, fn - 1))
            start = fn
    if start is not None and possession[start] is not None:
        segments.append((possession[start], start, len(possession) - 1))
    return segments

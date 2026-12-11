"""
Stage 2 — event detection, using the scouting categorization vocabulary.

Detected categories (from "Instrukcije za kategorizaciju"):
  Short pass / Long pass     completed pass to a teammate, by ball travel
  Through ball               long forward gain toward the opponent goal
  Failed pass                possession lost to an opponent via a traveled ball
  Intercept                  the opponent who cut that pass out (standalone)
  Challenge                  close-range duel for the ball; won/lost
  Pressure                   forcing the holder into an error without taking
                             the ball yourself
  Close control              clean reception + keeping the ball under pressure
  Link up                    reception under pressure followed by a quick
                             lay-off pass
  Dribble (att 1v1)          carrying the ball 8m+ within one possession spell

Every event carries `credits`: [(pid, grade, category)] so one action can
combine categories/bonuses, per the instructions. Duel scrambles (rapid
back-and-forth possession changes) merge into ONE challenge whose winner
is the last clean holder.

All distances are pitch meters (ball ground point / player feet, from the
geometry layer) and all windows are seconds converted with the video's fps.
Pitch zones use absolute pitch x when the calibration is absolute, otherwise
the two goalkeepers' average positions as goal anchors.
"""

import numpy as np

from . import config
from .possession import (possession_segments, ball_pitch_pos,
                         player_pitch_pos, nearest_player)


def _team_of(player_tracks, pid, fn):
    info = player_tracks[fn].get(pid)
    return info.get('team') if info else None


def _nearest_opponent(player_tracks, fn, pid, team, ball_pos,
                      radius=None):
    """(opponent_pid, dist_m) nearest to the ball, or (None, inf)."""
    opp_team = 3 - team if team in (1, 2) else None
    if opp_team is None:
        return None, float('inf')
    return nearest_player(player_tracks[fn], ball_pos,
                          max_dist=radius or config.DUEL_RADIUS_M,
                          teams=(opp_team,), exclude=pid)


def _player_pos(player_tracks, pid, fn):
    info = player_tracks[fn].get(pid)
    return player_pitch_pos(info) if info is not None else None


def _in_defensive_third(x, team, attack_dir, goal_x):
    """True if pitch x lies in `team`'s own defensive third.

    goal_x: (left goal x, right goal x) in the same pitch coordinates."""
    if attack_dir is None or team not in attack_dir or goal_x is None:
        return False
    left, right = goal_x
    third = (right - left) / 3
    if attack_dir[team] > 0:        # attacks right -> defends left third
        return x < left + third
    return x > right - third


def detect_events(player_tracks, ball_tracks, possession,
                  attack_dir=None, goal_x=None, fps=25):
    """Return a chronological list of event dicts with per-player credits."""
    events = []
    segments = possession_segments(possession)
    F = lambda sec: config.frames(sec, fps)  # noqa: E731
    max_event_gap = F(config.MAX_EVENT_GAP_S)
    scramble_window = F(config.SCRAMBLE_WINDOW_S)
    duel_min = F(config.DUEL_MIN_S)
    dribble_min = F(config.DRIBBLE_MIN_S)
    close_keep = F(config.CLOSE_CONTROL_KEEP_S)
    linkup_max = F(config.LINKUP_MAX_S)

    def ball_at(fn):
        return ball_pitch_pos(ball_tracks[fn]) if fn < len(ball_tracks) else None

    under_pressure_at = {}  # (pid, fn) -> opponent pid, cached for reuse

    def pressure_on(pid, fn):
        key = (pid, fn)
        if key not in under_pressure_at:
            bp = ball_at(fn)
            team = _team_of(player_tracks, pid, fn)
            opp = None
            if bp is not None and team in (1, 2):
                opp, _ = _nearest_opponent(player_tracks, fn, pid, team, bp)
            under_pressure_at[key] = opp
        return under_pressure_at[key]

    # ------------------------------------------------------------------
    # Transition events: passes / failed passes / challenges
    # ------------------------------------------------------------------
    raw_duels = []
    received_via_pass = {}  # segment start frame -> True (for close control)

    for (pid_a, sa, ea), (pid_b, sb, eb) in zip(segments, segments[1:]):
        if pid_a == pid_b or sb - ea > max_event_gap:
            continue
        team_a = _team_of(player_tracks, pid_a, ea)
        team_b = _team_of(player_tracks, pid_b, sb)
        if team_a is None or team_b is None:
            continue
        # Pass length = passer's feet at release -> receiver's feet at
        # reception. Measuring the BALL at the possession boundaries
        # underestimates it: possession hysteresis switches the holder only
        # after the ball has already arrived at the receiver.
        a_pos = _player_pos(player_tracks, pid_a, ea)
        b_pos = _player_pos(player_tracks, pid_b, sb)
        if a_pos is None:
            a_pos = ball_at(ea)
        if b_pos is None:
            b_pos = ball_at(sb)
        travel = (float(np.hypot(b_pos[0] - a_pos[0], b_pos[1] - a_pos[1]))
                  if a_pos is not None and b_pos is not None else 0.0)

        if team_a == team_b:
            # ---- completed pass: classify short / long / through ball ----
            is_long = travel >= config.LONG_PASS_M
            gain = 0.0
            if attack_dir and team_a in attack_dir and a_pos is not None \
                    and b_pos is not None:
                gain = (b_pos[0] - a_pos[0]) * attack_dir[team_a]
            categories = []
            if gain >= config.THROUGH_BALL_GAIN_M:
                categories.append(('through_ball', 'Through ball'))
            elif is_long:
                categories.append(('long_pass', 'Long pass'))
            else:
                categories.append(('short_pass', 'Short pass'))
            credits = [(pid_a, config.GRADES[categories[0][0]], categories[0][1])]
            presser = pressure_on(pid_a, ea)
            if presser is not None:
                credits.append((pid_a, config.GRADES['pass_pressure_bonus'],
                                'Under pressure'))
            events.append({
                'type': 'pass', 'category': categories[0][1],
                'frame': ea, 'end_frame': sb,
                'from': pid_a, 'to': pid_b, 'team': team_a,
                'credits': credits,
                'detail': f'{categories[0][1]} {pid_a} -> {pid_b} '
                          f'({travel:.1f}m, gain {gain:+.1f}m'
                          + (', under pressure)' if presser is not None else ')'),
            })
            received_via_pass[sb] = True

        elif travel >= config.MIN_PASS_TRAVEL_M:
            # ---- failed pass + standalone Intercept for the opponent ----
            is_long = travel >= config.LONG_PASS_M
            key = 'failed_long_pass' if is_long else 'failed_pass'
            credits = [(pid_a, config.GRADES[key], 'Failed pass'),
                       (pid_b, config.GRADES['intercept'], 'Intercept')]
            presser = pressure_on(pid_a, ea)
            if presser is not None and presser != pid_b:
                credits.append((presser, config.GRADES['pressure'], 'Pressure'))
            events.append({
                'type': 'failed_pass', 'category': 'Failed pass',
                'frame': ea, 'end_frame': sb,
                'from': pid_a, 'to': pid_b, 'team': team_a,
                'credits': credits,
                'detail': f'failed {"long " if is_long else ""}pass by {pid_a}, '
                          f'Intercept by {pid_b} ({travel:.1f}m)',
            })

        else:
            # ---- close-range turnover: raw Challenge (merged below) ----
            raw_duels.append({'frame': ea, 'end_frame': sb,
                              'winner': pid_b, 'loser': pid_a,
                              'team': team_b})

    # ------------------------------------------------------------------
    # Merge duel scrambles: rapid chains involving the same players are
    # ONE challenge whose winner is the last clean holder.
    # ------------------------------------------------------------------
    merged = []
    for d in raw_duels:
        if merged and d['frame'] - merged[-1][-1]['end_frame'] <= \
                scramble_window and \
                {d['winner'], d['loser']} & \
                {merged[-1][-1]['winner'], merged[-1][-1]['loser']}:
            merged[-1].append(d)
        else:
            merged.append([d])

    scramble_spans = []
    for group in merged:
        first, last = group[0], group[-1]
        winner = last['winner']
        # the main opponent: most frequent other participant
        others = [x for d in group for x in (d['winner'], d['loser'])
                  if x != winner]
        loser = max(set(others), key=others.count) if others else first['loser']
        win_team = _team_of(player_tracks, winner, last['end_frame'])
        credits = [(winner, config.GRADES['challenge_won'], 'Challenge won'),
                   (loser, config.GRADES['challenge_lost'], 'Challenge lost')]
        bp = ball_at(last['end_frame'])
        zone = ''
        if bp is not None and _in_defensive_third(bp[0], win_team,
                                                  attack_dir, goal_x):
            credits.append((winner, config.GRADES['defensive_zone_bonus'],
                            'Won in own third'))
            zone = ', in own third'
        n = len(group)
        events.append({
            'type': 'challenge', 'category': 'Challenge',
            'frame': first['frame'], 'end_frame': last['end_frame'],
            'winner': winner, 'loser': loser, 'team': win_team,
            'credits': credits,
            'detail': f'challenge: {winner} won ball off {loser}'
                      + (f' (scramble of {n} exchanges)' if n > 1 else '')
                      + zone,
        })
        scramble_spans.append((first['frame'], last['end_frame']))

    def in_scramble(fn):
        return any(s - duel_min <= fn <= e + duel_min
                   for s, e in scramble_spans)

    # ------------------------------------------------------------------
    # Per-segment events: Dribble, Close control, Link up,
    # and survived-pressure challenges
    # ------------------------------------------------------------------
    pass_from = {}  # pid -> sorted frames where pid completed a pass
    for e in events:
        if e['type'] == 'pass':
            pass_from.setdefault(e['from'], []).append(e['frame'])

    for pid, s, e_fn in segments:
        team = _team_of(player_tracks, pid, s)
        if team not in (1, 2):
            continue

        # ---- Dribble / att 1v1: carrying the ball far in one spell ----
        if e_fn - s >= dribble_min:
            p0 = _player_pos(player_tracks, pid, s)
            p1 = _player_pos(player_tracks, pid, e_fn)
            if p0 is not None and p1 is not None:
                carry = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
                if carry >= config.DRIBBLE_MIN_M:
                    events.append({
                        'type': 'dribble', 'category': 'Dribble',
                        'frame': s, 'end_frame': e_fn,
                        'from': pid, 'team': team,
                        'credits': [(pid, config.GRADES['dribble'], 'Dribble')],
                        'detail': f'dribble/carry by {pid} '
                                  f'({carry:.0f}m)',
                    })

        # ---- Close control / Link up: reception under pressure ----
        if received_via_pass.get(s) and not in_scramble(s):
            bp = ball_at(s)
            if bp is None:
                continue
            opp, _ = _nearest_opponent(player_tracks, s, pid, team, bp)
            if opp is None:
                continue
            laid_off = any(s < f <= s + linkup_max
                           for f in pass_from.get(pid, []))
            kept = e_fn - s >= close_keep
            if laid_off:
                events.append({
                    'type': 'link_up', 'category': 'Link up',
                    'frame': s, 'end_frame': e_fn,
                    'from': pid, 'team': team,
                    'credits': [(pid, config.GRADES['link_up'], 'Link up')],
                    'detail': f'link up: {pid} received under pressure from '
                              f'{opp} and laid the ball off',
                })
            elif kept:
                events.append({
                    'type': 'close_control', 'category': 'Close control',
                    'frame': s, 'end_frame': e_fn,
                    'from': pid, 'team': team,
                    'credits': [(pid, config.GRADES['close_control'],
                                 'Close control')],
                    'detail': f'close control: {pid} kept the ball under '
                              f'pressure from {opp}',
                })

    events.sort(key=lambda ev: ev['frame'])
    return events


def print_events(events, fps=25):
    print(f"  {len(events)} events detected:")
    for e in events:
        t = e['frame'] / fps
        grades = " ".join(f"[{c}: {g:+.1f} {pid}]" for pid, g, c in e['credits'])
        print(f"    f{e['frame']:>4} ({t:5.1f}s)  {e['type']:<14} "
              f"{e['detail']}  {grades}")

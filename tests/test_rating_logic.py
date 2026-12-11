import numpy as np

from player_rating import config
from player_rating.events import detect_events
from player_rating.possession import (compute_possession, possession_segments,
                                      team_possession)
from player_rating.rating import add_ratings
from team_assigner.goalkeeper import detect_goalkeepers
from team_assigner.team_roster import TeamRoster
from trackers.track_stabilizer import fix_swap_pairs, merge_fragmented_tracks


def _player(x, y, team, h=60):
    return {'bbox': [x - 10, y - h, x + 10, y], 'team': team,
            'position_transformed': [x / 10, y / 10]}


def _ball(x, y, lost=False):
    return {1: {'bbox': [x - 2, y - 4, x + 2, y], 'detected': True,
                'lost': lost, 'position_transformed': [x / 10, y / 10]}}


def test_possession_hysteresis_and_lost_ball():
    players, balls = [], []
    for fn in range(60):
        players.append({1: _player(100, 100, 1), 2: _player(500, 100, 2)})
        bx = 100 if fn < 20 else 500
        balls.append(_ball(bx, 100, lost=fn >= 40))
    pos = compute_possession(players, balls, fps=25)
    assert pos[10] == 1
    assert pos[30] == 2
    assert pos[59] is None  # lost ball long enough -> nobody
    teams = team_possession(players, pos)
    assert teams[10] == 1 and teams[30] == 2 and teams[59] == 0


def test_pass_detected_in_meters():
    players, balls = [], []
    for fn in range(60):
        players.append({1: _player(100, 100, 1), 3: _player(300, 100, 1)})
        balls.append(_ball(100 if fn < 25 else 300, 100))
    pos = compute_possession(players, balls, fps=25)
    events = detect_events(players, balls, pos, fps=25)
    passes = [e for e in events if e['type'] == 'pass']
    assert len(passes) == 1
    assert passes[0]['from'] == 1 and passes[0]['to'] == 3
    # 200 px at 10 px/m = 20 m >= LONG_PASS_M
    assert passes[0]['category'] == 'Long pass'


def test_rating_shrinks_with_few_actions():
    base = dict(minutes=0.5, points_per_10min=0, pass_accuracy=np.nan,
                challenge_win_rate=np.nan, distance_per_min=100,
                sprints_per_10min=0, sprints=0, role='midfielder')
    stats = {
        1: dict(base, points_per_10min=50, actions=1),
        2: dict(base, points_per_10min=0, actions=1),
        3: dict(base, points_per_10min=25, actions=1),
        4: dict(base, points_per_10min=50, actions=60, minutes=60),
    }
    add_ratings(stats)
    assert 5.0 < stats[1]['rating'] < stats[1]['rating_raw']
    assert stats[4]['rating'] - 5 > 0.85 * (stats[4]['rating_raw'] - 5)
    assert stats[1]['confidence'] == 'low' and stats[4]['confidence'] == 'high'


def test_goalkeepers_use_pitch_x_not_screen_x():
    # camera pans: screen x of the keeper changes, pitch x stays deep
    frames = []
    for fn in range(50):
        pan = fn * 20
        f = {}
        f[1] = {'bbox': [900 - pan, 400, 920 - pan, 460],
                'position_transformed': [5.0, 34.0]}          # keeper
        for k in range(2, 8):
            f[k] = {'bbox': [100 * k, 400, 100 * k + 20, 460],
                    'position_transformed': [40.0 + 3 * k, 30.0]}
        frames.append(f)
    roster = TeamRoster({i: 1 for i in range(1, 8)})
    gks = detect_goalkeepers(frames, roster)
    assert gks['left'] == 1


def test_swap_fix_uses_body_heights():
    frames = []
    for fn in range(40):
        a, b = (_player(100, 300, 1, h=200), _player(150, 300, 2, h=200))
        frames.append({1: a, 2: b} if fn < 20 else {1: b, 2: a})
    roster = TeamRoster({1: 1, 2: 2},
                        {1: [[0, 1], [20, 2]], 2: [[0, 2], [20, 1]]})
    pairs = fix_swap_pairs(frames, roster)
    assert pairs == [(1, 2)]
    assert frames[30][1]['team'] == 1


def test_merge_fragment_after_short_gap():
    frames = [{} for _ in range(30)]
    for fn in range(0, 10):
        frames[fn][5] = _player(100 + fn, 300, 1)
    for fn in range(14, 30):
        frames[fn][9] = _player(118 + fn, 300, 1)
    roster = TeamRoster({5: 1, 9: 1})
    rename = merge_fragmented_tracks(frames, roster)
    assert rename == {9: 5}
    assert 5 in frames[20] and 9 not in frames[20]


def test_config_frames_helper():
    assert config.frames(0.48, 25) == 12
    assert config.frames(0.48, 50) == 24
    assert config.frames(0.0, 25) == 1


def test_segments_roundtrip():
    assert possession_segments([None, 1, 1, 2, None]) == [(1, 1, 2), (2, 3, 3)]

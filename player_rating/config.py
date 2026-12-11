"""
All tunable constants for the player rating system.

Grades follow the scouting instructions ("Word sa uputama za ocene"):
actions are graded in 0.5 steps (A+0.5, A+1, A+1.5 ... / A-0.5, A-1),
good actions add, bad actions subtract, and one action can carry several
categories. Categories use the vocabulary from "Instrukcije za
kategorizaciju" (Short pass, Long pass, Through ball, Challenge,
Pressure, Intercept, Close control, Link up, Dribble, Pace...).

Distances are in METERS on the pitch (from the geometry layer), durations
in SECONDS; both are converted per video using its own calibration and fps,
so the same values work for any camera, zoom level or frame rate.
"""

# ---- Stage 1: possession ----------------------------------------------------
MAX_BALL_DISTANCE_M = 2.5      # ball must be this close to a player's feet (box
                               # bottom-center + detection noise ≈ 0.5 m)
MIN_POSSESSION_S = 0.16        # time a challenger must be nearest to take over
FREE_BALL_TAKE_S = 0.08        # time to claim a ball nobody holds
POSSESSION_LOSS_S = 0.48       # ball away from everyone this long -> nobody holds

# ---- Stage 2: events ---------------------------------------------------------
MIN_PASS_TRAVEL_M = 3.0        # opponent gain counts as failed pass/intercept
                               # only if loser and winner stood at least this far
                               # apart (closer = a Challenge for the ball)
MAX_EVENT_GAP_S = 2.0          # possession changes further apart than this are
                               # not connected into an event (ball lost/out)
DUEL_RADIUS_M = 1.8            # opponent within this radius of the ball = contact
DUEL_MIN_S = 0.2               # contested window must last this long

LONG_PASS_M = 13.0             # pass traveling at least this far = Long pass
THROUGH_BALL_GAIN_M = 12.0     # forward gain toward opponent goal for Through ball
SCRAMBLE_WINDOW_S = 1.6        # duels closer together than this merge into one
DRIBBLE_MIN_M = 8.0            # holder must carry the ball this far
DRIBBLE_MIN_S = 0.48           # ... over at least this long
CLOSE_CONTROL_KEEP_S = 0.4     # keep the ball this long under pressure = Close control
LINKUP_MAX_S = 1.6             # reception under pressure + pass within this = Link up

# ---- Stage 3: movement --------------------------------------------------------
SMOOTH_WINDOW_S = 0.48         # centered rolling mean on positions
MAX_PLAYER_SPEED_MS = 12.0     # steps implying faster than this are tracker noise
SPRINT_SPEED_KMH = 20.0        # sprint threshold (Pace category)
SPRINT_MIN_SECONDS = 0.6       # sustained at least this long
SPEED_WINDOW_SECONDS = 0.4     # speed measured over this window

# ---- Stage 4: grading ----------------------------------------------------------
MIN_TRACK_S = 2.0              # players tracked less than this are not rated


def frames(seconds, fps):
    """Duration in seconds -> whole frames at this video's fps (≥1)."""
    return max(1, int(round(seconds * fps)))


# A-style grades in 0.5 steps: every good action adds, every bad one subtracts.
GRADES = {
    "short_pass": +0.5,
    "long_pass": +1.0,
    "through_ball": +1.5,          # deep low pass in behind — merits a good grade
    "pass_pressure_bonus": +0.5,   # completed while an opponent breathes down the neck
    "failed_pass": -0.5,
    "failed_long_pass": -1.0,      # losing a long/deep attempt hurts more
    "intercept": +1.0,             # always a standalone category
    "challenge_won": +1.0,
    "challenge_lost": -0.5,
    "defensive_zone_bonus": +0.5,  # winning the ball in your own third is worth more
    "pressure": +0.5,              # forcing the holder into an error
    "close_control": +0.5,         # clean reception/control under pressure
    "link_up": +1.0,               # receive under pressure, lay off, continue
    "dribble": +1.0,               # att 1v1 / carrying the ball 8m+
    "sprint": +0.25,               # Pace
}

# Role split inside each team by average depth (GK comes from detection)
ROLE_DEFENDER_PCT = 0.35       # deepest 35% of a team's outfielders = defenders
ROLE_ATTACKER_PCT = 0.30       # highest 30% = attackers; the rest = midfielders

# 0-10 rating weights — metrics are normalized per minute on pitch and within
# role groups (GK / defender / midfielder / attacker) when the group has ≥3
# players, otherwise across all outfield players.
RATING_WEIGHTS = {
    "points_rate": 0.35,        # graded points per 10 minutes
    "pass_accuracy": 0.20,
    "challenge_win_rate": 0.15,
    "distance_rate": 0.20,      # meters per minute (Effort)
    "sprint_rate": 0.10,        # sprints per 10 minutes (Pace)
}

# Sample-size shrinkage: a rating built on few actions is pulled toward the
# neutral 5.0. With n graded actions the deviation from 5.0 is kept at
# n / (n + RATING_PRIOR_ACTIONS); 30 seconds of football can't justify a 9.
RATING_PRIOR_ACTIONS = 6
# Confidence label thresholds: (min actions, min minutes) for medium / high
CONFIDENCE_MEDIUM = (5, 5.0)
CONFIDENCE_HIGH = (15, 20.0)

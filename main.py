"""Football video analysis pipeline.

    python main.py                          # sample clip, default settings
    python main.py --video input_videos/x.mp4 --tracker botsort
    python main.py --help

Every expensive stage is cached under stubs/<video>_<hash>/ with a key that
includes the models and parameters it depends on, so reruns are fast and a
different video / model / setting can never pick up stale results.
"""

import json
import os
import pickle

import cv2
import numpy as np

from geometry import (Geometry, estimate_camera_motion, keypoint_calibration,
                      manual_calibration, translation_series, PITCH_LENGTH)
from pitch_map import PitchMap
from player_rating import rate_players, team_possession
from settings import MANUAL_CALIBRATIONS, parse_args
from speed_and_distance_estimator import SpeedAndDistance_Estimator
from team_assigner import TeamAssigner, TeamAssignerSiglip, TeamRoster
from team_assigner.goalkeeper import assign_goalkeeper_teams
from trackers import Tracker
from trackers.track_stabilizer import (fix_swap_pairs, merge_fragmented_tracks,
                                       remove_duplicate_tracks,
                                       remove_short_tracks, renumber_players)
from utils import StageCache, VideoSource, stream_draw_save


def assign_teams(cfg, cache, tracks_key, frames, tracks):
    roster_path = cache.path('roster', tracks=tracks_key,
                             siglip=cfg.use_siglip).replace('.pkl', '.json')
    all_ids = {pid for f in tracks['players'] for pid in f}
    roster = TeamRoster.load(roster_path) if cache.enabled else None
    if roster is not None and roster.covers(all_ids):
        roster.apply_to_tracks(tracks['players'], cfg.team_colors)
        print(f"Team assignment: cached roster ({roster.summary()})")
        return roster

    assigner = None
    if cfg.use_siglip:
        try:
            # raw 768-D embeddings: UMAP can distort ambiguous jerseys
            assigner = TeamAssignerSiglip(use_umap=False)
            assigner.fit(frames, tracks['players'], num_fit_frames=50)
            print("Team assignment: SigLIP embedding clustering")
        except Exception as e:  # model download / torch problems
            print(f"SigLIP unavailable ({e}); falling back to color clustering")
            assigner = None
    if assigner is None:
        assigner = TeamAssigner()
        assigner.assign_team_color(frames, tracks['players'])
        print("Team assignment: color clustering")
    cadence = 15 if isinstance(assigner, TeamAssignerSiglip) else 1
    assigner.assign_teams_to_tracks(frames, tracks['players'], cfg.team_colors,
                                    classify_every=cadence)
    roster = assigner.roster
    roster.save(roster_path)
    print(f"Team roster saved to {roster_path} ({roster.summary()})")
    return roster


def build_geometry(cfg, cache, frames, tracks, motion):
    """Camera motion + pitch calibration -> Geometry (see geometry/)."""
    calib, absolute = None, False
    if cfg.pitch_model and os.path.exists(cfg.pitch_model):
        path = cache.path('pitch_calib', model=cfg.pitch_model,
                          every=cfg.pitch_every)
        calib = cache.load(path)
        if calib is None:
            calib = keypoint_calibration(frames, cfg.pitch_model, motion,
                                         every=cfg.pitch_every,
                                         device=cfg.device)
            cache.save(path, calib)
        absolute = bool(calib)
        print(f"Geometry: pitch keypoints calibrated {len(calib)} keyframe(s)")
    if not calib:
        manual = MANUAL_CALIBRATIONS.get(os.path.basename(cfg.video))
        if manual:
            calib = manual_calibration(manual['pixel'], manual['pitch'])
            print("Geometry: manual 4-point calibration (relative meters)")
        else:
            print("Geometry: no calibration — meters estimated from player "
                  "height (add models/pitch.pt for real pitch coordinates)")

    geo = Geometry(motion, calib, absolute=absolute,
                   player_tracks=tracks['players'], frame_h=frames.height)
    if geo.absolute:
        inside = geo.sanity_check(tracks['players'])
        print(f"  {inside:.0%} of player positions fall on the pitch")
        if inside < 0.8:
            print("  Calibration looks wrong — falling back to height-based meters")
            geo = Geometry(motion, None, player_tracks=tracks['players'],
                           frame_h=frames.height)
    return geo


def add_positions(tracks, geo):
    """position (image), position_adjusted (reference frame px) and
    position_transformed (pitch meters) for every player/referee/ball."""
    for obj, obj_tracks in tracks.items():
        for fn, frame in enumerate(obj_tracks):
            if not frame:
                continue
            ids, pts = [], []
            for tid, info in frame.items():
                b = info['bbox']
                if obj == 'ball':
                    if info.get('lost'):
                        info['position'] = info['position_adjusted'] = None
                        info['position_transformed'] = None
                        continue
                    info['position'] = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                    ground = ((b[0] + b[2]) / 2, b[3])  # where it touches grass
                else:
                    ground = ((b[0] + b[2]) / 2, b[3])  # feet
                    info['position'] = ground
                ids.append(tid)
                pts.append(ground)
            if not pts:
                continue
            ref = geo.to_ref(fn, pts)
            pitch = geo.to_pitch(fn, pts)
            for tid, r, p in zip(ids, ref, pitch):
                frame[tid]['position_adjusted'] = r.tolist()
                frame[tid]['position_transformed'] = p.tolist()


def track_ball(cfg, cache, tracker, frames, tracks, motion):
    deltas = translation_series(motion)
    h, w = frames.height, frames.width
    bdet = cfg.ball_detector if tracker.ball_model is not None else cfg.detector
    cand = cache.load(cache.path('ball_candidates', model=bdet, imgsz=cfg.imgsz))
    if cand is None:
        cand = tracker.get_ball_candidates(frames)
        cache.save(cache.path('ball_candidates', model=bdet, imgsz=cfg.imgsz), cand)

    def select(c):
        return tracker.select_ball_trajectory(c, tracks['players'],
                                              camera_movement=deltas,
                                              frame_w=w, frame_h=h,
                                              max_interp_gap=int(2 * frames.fps))

    print("Ball trajectory:")
    tracks['ball'] = select(cand)
    gap_stub = cache.path('ball_gap_candidates', model=bdet)
    for _ in range(2):  # predict -> zoomed search -> reselect, twice
        cand = tracker.detect_ball_in_gaps(frames, cand, tracks['ball'],
                                           stub_path=gap_stub)
        tracks['ball'] = select(cand)
    cand = tracker.track_ball_through_gaps(frames, cand, tracks['ball'])
    cand = tracker.track_ball_optical_flow(frames, cand, tracks['ball'])
    cand = tracker.detect_ball_tiled(frames, cand, tracks['ball'],
                                     stub_path=cache.path('ball_tile_candidates',
                                                          model=bdet))
    tracks['ball'] = select(cand)


def apply_overrides(cfg, roster, gk_result):
    if not os.path.exists(cfg.overrides):
        with open(cfg.overrides, 'w') as f:
            json.dump({
                "_help": ("Manual team fixes, applied last (they win over all "
                          "automatic assignment). player_teams maps a player's "
                          "number (shown in the video) to a team: 1 = white, "
                          "2 = blue. swap_goalkeepers: true flips both keepers. "
                          "Example: \"player_teams\": {\"17\": 2}"),
                "player_teams": {},
                "swap_goalkeepers": False,
            }, f, indent=2)
        print(f"Created {cfg.overrides} — edit it to fix any player's team")
        return
    with open(cfg.overrides) as f:
        ov = json.load(f)
    if ov.get('swap_goalkeepers') and gk_result:
        for side, (pid, team) in gk_result.items():
            roster.set_team(pid, 3 - team)
            print(f"  Override: swapped {side} goalkeeper ({pid}) to team {3 - team}")
    for pid, team in ov.get('player_teams', {}).items():
        roster.set_team(int(pid), int(team))
        print(f"  Override: player {pid} -> team {team}")


def export_predictions(out_dir, tracks):
    """Machine-readable predictions for tools/evaluate.py and
    tools/export_ball_dataset.py: players in MOT format (1-based frames),
    ball per frame as CSV, and the full tracks as a pickle."""
    with open(os.path.join(out_dir, 'players_mot.txt'), 'w') as f:
        for fn, frame in enumerate(tracks['players']):
            for pid, info in frame.items():
                x1, y1, x2, y2 = info['bbox']
                f.write(f"{fn + 1},{int(pid)},{x1:.1f},{y1:.1f},{x2 - x1:.1f},"
                        f"{y2 - y1:.1f},1,{int(info.get('team', -1))},-1,-1\n")
    with open(os.path.join(out_dir, 'ball.csv'), 'w') as f:
        f.write("frame,x,y,detected,lost,pitch_x,pitch_y\n")
        for fn, frame in enumerate(tracks['ball']):
            b = frame.get(1)
            if not b:
                f.write(f"{fn},,,0,1,,\n")
                continue
            x, y = (b['bbox'][0] + b['bbox'][2]) / 2, (b['bbox'][1] + b['bbox'][3]) / 2
            p = b.get('position_transformed') or ('', '')
            f.write(f"{fn},{x:.1f},{y:.1f},{int(bool(b.get('detected')))},"
                    f"{int(bool(b.get('lost')))},{p[0]},{p[1]}\n")
    with open(os.path.join(out_dir, 'tracks.pkl'), 'wb') as f:
        pickle.dump(tracks, f)


def main(cfg=None):
    cfg = cfg or parse_args()
    os.makedirs(cfg.output_dir, exist_ok=True)
    frames = VideoSource(cfg.video)
    fps = frames.fps
    cache = StageCache(cfg.video, root=cfg.cache_dir, enabled=cfg.use_cache)
    print(f"Video: {cfg.video} — {len(frames)} frames @ {fps:.2f} fps, "
          f"{frames.width}x{frames.height}; cache {cache.dir}")

    # ---------------------------------------------------------------- tracking
    tracker = Tracker(cfg.detector, ball_model_path=cfg.ball_detector,
                      imgsz=cfg.imgsz, det_conf=cfg.det_conf,
                      tracker_type=cfg.tracker, device=cfg.device)
    tracks_key = dict(model=cfg.detector, imgsz=cfg.imgsz, conf=cfg.det_conf,
                      tracker=cfg.tracker)
    tracks_path = cache.path('tracks', **tracks_key)
    tracks = tracker.get_object_tracks(frames, read_from_stub=cfg.use_cache,
                                       stub_path=tracks_path, fps=fps)
    tracks['players'] = tracker.interpolate_player_positions(tracks['players'])

    # Camera motion (pan + zoom) from background features, players masked
    motion_path = cache.path('camera_motion', tracks=tracks_path)
    motion = cache.load(motion_path)
    if motion is None:
        motion = estimate_camera_motion(frames, tracks['players'],
                                        tracks['referees'])
        cache.save(motion_path, motion)
    to_ref = Geometry(motion).to_ref

    # ---------------------------------------------------------------- teams
    roster = assign_teams(cfg, cache, tracks_path, frames, tracks)

    print("Track stabilization:")
    remove_duplicate_tracks(tracks['players'], roster)
    fix_swap_pairs(tracks['players'], roster)
    merge_fragmented_tracks(tracks['players'], roster, to_ref=to_ref,
                            max_gap=int(round(1.8 * fps)))
    remove_short_tracks(tracks['players'], roster, fps=fps)
    tracks['players'] = tracker.interpolate_player_positions(
        tracks['players'], max_gap=int(round(1.8 * fps)))
    roster.apply_to_tracks(tracks['players'], cfg.team_colors)

    # ---------------------------------------------------------------- geometry
    geo = build_geometry(cfg, cache, frames, tracks, motion)
    add_positions(tracks, geo)

    print("Goalkeepers:")
    gk_result = assign_goalkeeper_teams(tracks['players'], roster)
    mapping = renumber_players(tracks['players'], roster,
                               gk_pids=[pid for pid, _ in gk_result.values()])
    gk_result = {side: (mapping.get(pid, pid), team)
                 for side, (pid, team) in gk_result.items()}
    apply_overrides(cfg, roster, gk_result)
    roster.apply_to_tracks(tracks['players'], cfg.team_colors)
    roster.save(os.path.join(cfg.output_dir, 'team_roster_final.json'))
    print(f"Final roster ({roster.summary()})")

    # ---------------------------------------------------------------- ball
    track_ball(cfg, cache, tracker, frames, tracks, motion)
    add_positions({'ball': tracks['ball']}, geo)

    SpeedAndDistance_Estimator(fps=fps).add_speed_and_distance_to_tracks(tracks)

    # ---------------------------------------------------------------- ratings
    if geo.absolute:
        goal_x = (0.0, PITCH_LENGTH)
    else:
        gk_x = {}
        for side, (pid, _) in gk_result.items():
            xs = [f[pid]['position_transformed'][0] for f in tracks['players']
                  if pid in f and f[pid].get('position_transformed')]
            if xs:
                gk_x[side] = float(np.mean(xs))
        goal_x = (gk_x['left'], gk_x['right']) if len(gk_x) == 2 else None

    stats, possession = rate_players(
        tracks, fps=fps, gk_teams=gk_result, goal_x=goal_x, debug=cfg.debug,
        xlsx_path=os.path.join(cfg.output_dir, 'player_ratings.xlsx'),
        csv_path=os.path.join(cfg.output_dir, 'player_ratings.csv'))

    # Team ball control from the SAME smoothed possession the ratings use.
    # 0 = nobody has the ball (loose / in the air / lost) — no longer
    # silently credited to whoever had it last.
    team_ctrl = np.array(team_possession(tracks['players'], possession))
    for fn, pid in enumerate(possession):
        if pid is not None and pid in tracks['players'][fn]:
            tracks['players'][fn][pid]['has_ball'] = True
    t1, t2 = int((team_ctrl == 1).sum()), int((team_ctrl == 2).sum())
    held = max(1, t1 + t2)
    control = {
        "team_1_percent": round(100 * t1 / held, 2),
        "team_2_percent": round(100 * t2 / held, 2),
        "no_possession_percent": round(100 * (team_ctrl == 0).mean(), 2),
        "per_frame": team_ctrl.tolist(),
    }
    with open(os.path.join(cfg.output_dir, 'team_ball_control.json'), 'w') as f:
        json.dump(control, f)
    print(f"Ball control: team 1 {control['team_1_percent']}% / team 2 "
          f"{control['team_2_percent']}% of possessed time "
          f"({control['no_possession_percent']}% loose/unknown)")

    # ---------------------------------------------------------------- outputs
    export_predictions(cfg.output_dir, tracks)
    pitch_map = PitchMap()
    pitch_map.calibrate(tracks['players'], absolute=geo.absolute,
                        gk_left=dict((s, p) for s, (p, _) in gk_result.items()).get('left'),
                        gk_right=dict((s, p) for s, (p, _) in gk_result.items()).get('right'))
    map_path = os.path.join(cfg.output_dir, 'player_map.png')
    cv2.imwrite(map_path, pitch_map.average_position_map(tracks['players']))
    print(f"Pitch map: {map_path}")

    if cfg.draw_video:
        tracker.add_smoothed_bboxes(tracks['players'])
        tracker.add_smoothed_bboxes(tracks['referees'])
        out = os.path.join(cfg.output_dir, 'output_video.mp4')
        stream_draw_save(cfg.video,
                         lambda frame, i: tracker.draw_frame(frame, tracks, i),
                         out, fps=fps)
        print(f"Video: {out}")
    frames.close()
    return tracks, stats


if __name__ == '__main__':
    main()

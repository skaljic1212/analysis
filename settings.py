"""Run settings: defaults here, overridable from the command line.

    python main.py --video input_videos/match.mp4 --tracker botsort
    python main.py --help
"""

import argparse
from dataclasses import dataclass, field, fields

# Manual 4-point calibrations, used only when no pitch keypoint model is
# available. Keyed by video file name; pixel points are on FRAME 0 of that
# video, pitch points are meters in an arbitrary (relative) frame.
MANUAL_CALIBRATIONS = {
    "08fd33_4.mp4": {
        "pixel": [[110, 1035], [265, 275], [910, 260], [1640, 915]],
        "pitch": [[0, 68], [0, 0], [23.32, 0], [23.32, 68]],
    },
}


@dataclass
class Settings:
    video: str = 'input_videos/08fd33_4.mp4'
    output_dir: str = 'output_videos'
    cache_dir: str = 'stubs'
    use_cache: bool = True

    # detection / tracking
    detector: str = 'models/best.pt'
    ball_detector: str = 'models/ball.pt'
    imgsz: int = 1280
    det_conf: float = 0.1
    tracker: str = 'bytetrack'          # 'bytetrack' | 'botsort' (ReID)
    device: str = None                  # None = auto, or 'cpu' / 'mps' / '0'

    # team assignment
    use_siglip: bool = True

    # geometry
    pitch_model: str = 'models/pitch.pt'
    pitch_every: int = 10               # run the keypoint model every N frames

    overrides: str = 'team_overrides.json'
    debug: bool = False
    draw_video: bool = True

    team_colors: dict = field(default_factory=lambda: {
        1: (255, 255, 255), 2: (255, 0, 0)})   # BGR: white, blue


def parse_args(argv=None):
    s = Settings()
    ap = argparse.ArgumentParser(description="Football video analysis")
    for f in fields(Settings):
        if f.name == 'team_colors':
            continue
        default = getattr(s, f.name)
        flag = '--' + f.name.replace('_', '-')
        if isinstance(default, bool):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction,
                            default=default)
        else:
            typ = type(default) if default is not None else str
            ap.add_argument(flag, type=typ, default=default)
    ns = ap.parse_args(argv)
    for k, v in vars(ns).items():
        setattr(s, k, v)
    return s

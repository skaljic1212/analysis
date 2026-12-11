from utils import measure_distance


class SpeedAndDistance_Estimator:
    """Per-player speed (km/h) and running distance (m) over short windows,
    from pitch positions in meters. Uses the video's real frame rate (the old
    hardcoded 24 fps overstated every speed by ~4% on 25 fps footage)."""

    def __init__(self, fps=25, window_seconds=0.4):
        self.frame_rate = float(fps)
        self.frame_window = max(1, int(round(window_seconds * fps)))

    def add_speed_and_distance_to_tracks(self, tracks):
        total_distance = {}
        for obj, object_tracks in tracks.items():
            if obj in ("ball", "referees"):
                continue
            n = len(object_tracks)
            for frame_num in range(0, n, self.frame_window):
                last_frame = min(frame_num + self.frame_window, n - 1)
                if last_frame <= frame_num:
                    continue
                for track_id in object_tracks[frame_num]:
                    if track_id not in object_tracks[last_frame]:
                        continue
                    start = object_tracks[frame_num][track_id].get('position_transformed')
                    end = object_tracks[last_frame][track_id].get('position_transformed')
                    if start is None or end is None:
                        continue
                    d = measure_distance(start, end)
                    speed_kmh = d / ((last_frame - frame_num) / self.frame_rate) * 3.6
                    total = total_distance.setdefault(obj, {})
                    total[track_id] = total.get(track_id, 0.0) + d
                    for fb in range(frame_num, last_frame):
                        if track_id in object_tracks[fb]:
                            object_tracks[fb][track_id]['speed'] = speed_kmh
                            object_tracks[fb][track_id]['distance'] = total[track_id]

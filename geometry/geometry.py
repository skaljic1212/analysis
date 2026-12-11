"""One place that answers "where is this on the pitch, in meters?".

Every downstream stage (stabilization, goalkeepers, possession, events,
movement, roles, maps) asks Geometry instead of comparing raw pixels, so
thresholds are expressed in meters and stay valid when the camera pans or
zooms or when a different video is used.
"""

import numpy as np

from .camera_motion import apply_h
from .pitch import PITCH_LENGTH, PLAYER_BOX_HEIGHT_M


class Geometry:
    def __init__(self, motion, calib=None, absolute=False, player_tracks=None,
                 frame_h=1080):
        """
        motion:  list of 3x3, frame-i pixels -> reference (frame 0) pixels
        calib:   {keyframe: G} with G: reference pixels -> pitch meters, or None
        absolute: True if calib gives absolute pitch coordinates (0..105 m)
        player_tracks: used to estimate local scale from player heights
        """
        self.M = motion
        self.n = len(motion)
        self.absolute = bool(calib) and absolute
        self.calibrated = bool(calib)
        self._G_for = self._assign_keyframes(calib) if calib else None
        self._scale = self._fit_scale(player_tracks) if player_tracks else None
        # metric frame for uncalibrated videos: reference pixels scaled by
        # the median pixels-per-meter of the whole clip
        self._global_ppm = (np.nanmedian([s[0] + s[1] * frame_h / 2
                                          for s in self._scale if s is not None])
                            if self._scale else 50.0)

    # ------------------------------------------------------------------ setup
    def _assign_keyframes(self, calib):
        keys = np.array(sorted(calib))
        G_for = []
        for i in range(self.n):
            k = keys[np.argmin(np.abs(keys - i))]
            G_for.append(calib[int(k)])
        return G_for

    def _fit_scale(self, player_tracks):
        """Per frame (a, b): player box height in px ≈ a + b * foot_y."""
        out = []
        prev = None
        for fn in range(self.n):
            pt = player_tracks[fn] if fn < len(player_tracks) else {}
            ys, hs = [], []
            for info in pt.values():
                b = info['bbox']
                h = b[3] - b[1]
                w = b[2] - b[0]
                if h > 0 and 1.4 < h / max(w, 1) < 5.0:   # upright players only
                    ys.append(b[3])
                    hs.append(h)
            fit = None
            if len(hs) >= 6:
                ys, hs = np.array(ys), np.array(hs)
                A = np.vstack([np.ones_like(ys), ys]).T
                coef, *_ = np.linalg.lstsq(A, hs, rcond=None)
                # one robust refit without the worst 20%
                res = np.abs(A @ coef - hs)
                keep = res <= np.quantile(res, 0.8)
                if keep.sum() >= 4:
                    coef, *_ = np.linalg.lstsq(A[keep], hs[keep], rcond=None)
                if coef[1] >= 0 and coef[0] + coef[1] * 200 > 5:
                    fit = (coef[0] / PLAYER_BOX_HEIGHT_M,
                           coef[1] / PLAYER_BOX_HEIGHT_M)
            if fit is None and len(hs) >= 1:
                fit = (float(np.median(hs)) / PLAYER_BOX_HEIGHT_M, 0.0)
            if fit is None:
                fit = prev
            out.append(fit)
            prev = fit
        # back-fill leading Nones
        first = next((s for s in out if s is not None), None)
        return [s if s is not None else first for s in out] if first else None

    # ------------------------------------------------------------ transforms
    def to_ref(self, fn, pts):
        return apply_h(self.M[min(fn, self.n - 1)], pts)

    def to_pitch(self, fn, pts):
        """Pitch meters (absolute if self.absolute) for image points of frame fn."""
        fn = min(fn, self.n - 1)
        if self._G_for is not None:
            return apply_h(self._G_for[fn] @ self.M[fn], pts)
        return self.to_ref(fn, pts) / self._global_ppm

    def px_per_m(self, fn, y):
        if not self._scale:
            return self._global_ppm
        a, b = self._scale[min(fn, self.n - 1)]
        return max(5.0, a + b * y)

    def dist_m(self, fn, p, q):
        """Ground distance in meters between two image points of frame fn."""
        if self._G_for is not None:
            a, b = self.to_pitch(fn, [p, q])
            return float(np.hypot(*(a - b)))
        d = float(np.hypot(p[0] - q[0], p[1] - q[1]))
        return d / self.px_per_m(fn, (p[1] + q[1]) / 2)

    def meters_to_px(self, fn, meters, y):
        return meters * self.px_per_m(fn, y)

    # --------------------------------------------------------------- helpers
    def sanity_check(self, player_tracks, sample_every=10):
        """Fraction of players projected inside the (extended) pitch. Low
        values mean the calibration is wrong; callers then fall back."""
        if not self.absolute:
            return 1.0
        inside = total = 0
        for fn in range(0, min(self.n, len(player_tracks)), sample_every):
            feet = [((i['bbox'][0] + i['bbox'][2]) / 2, i['bbox'][3])
                    for i in player_tracks[fn].values()]
            if not feet:
                continue
            p = self.to_pitch(fn, feet)
            total += len(p)
            inside += int(((p[:, 0] > -8) & (p[:, 0] < PITCH_LENGTH + 8)
                           & (p[:, 1] > -8) & (p[:, 1] < 76)).sum())
        return inside / total if total else 0.0

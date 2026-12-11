"""Global camera motion: pan, tilt AND zoom.

For each pair of consecutive frames a similarity transform (translation +
rotation + uniform scale = zoom) is fitted with RANSAC to background
features tracked by optical flow. Player boxes are masked out so moving
players don't count as camera motion; RANSAC rejects the rest (ball, static
broadcast overlays). Chaining the transforms gives, for every frame i, a 3x3
matrix M[i] mapping frame-i pixels into the pixel coordinates of frame 0
(the "reference frame"), so positions from different frames become
directly comparable.

This replaces the original estimator, which (a) took the single feature
with the LARGEST displacement as the camera motion (an outlier by
construction), (b) handled translation only, and (c) subtracted the
per-frame delta instead of the accumulated motion from positions.
"""

import cv2
import numpy as np


def _player_mask(shape, boxes, scale, pad=6):
    mask = np.full(shape, 255, dtype=np.uint8)
    for b in boxes:
        x1, y1, x2, y2 = (int(v * scale) for v in b)
        cv2.rectangle(mask, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), 0, -1)
    return mask


def estimate_camera_motion(frames, player_tracks=None, referee_tracks=None,
                           scale=0.5, max_corners=400):
    """Return list of 3x3 float64 matrices, frame i pixels -> frame 0 pixels."""
    n = len(frames)
    M = [np.eye(3)] * n
    if n == 0:
        return M

    def gray(i):
        g = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA)

    def boxes(i):
        out = []
        for tr in (player_tracks, referee_tracks):
            if tr is not None and i < len(tr):
                out += [info['bbox'] for info in tr[i].values()]
        return out

    S = np.diag([scale, scale, 1.0])
    S_inv = np.linalg.inv(S)
    prev = gray(0)
    cum = np.eye(3)
    lk = dict(winSize=(21, 21), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    for i in range(1, n):
        cur = gray(i)
        mask = _player_mask(prev.shape, boxes(i - 1), scale)
        p0 = cv2.goodFeaturesToTrack(prev, maxCorners=max_corners,
                                     qualityLevel=0.01, minDistance=8,
                                     blockSize=7, mask=mask)
        A = None
        if p0 is not None and len(p0) >= 8:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **lk)
            # forward-backward check drops unreliable tracks
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **lk)
            fb = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
            ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
            if ok.sum() >= 8:
                # maps current-frame points onto previous-frame points
                A, inl = cv2.estimateAffinePartial2D(
                    p1[ok], p0[ok], method=cv2.RANSAC,
                    ransacReprojThreshold=1.0, maxIters=2000, confidence=0.99)
                if A is not None and inl is not None and inl.sum() < 6:
                    A = None
        step = np.eye(3)
        if A is not None:
            step[:2] = A
            step = S_inv @ step @ S  # back to full-resolution pixels
        cum = cum @ step
        M[i] = cum.copy()
        prev = cur
    return M


def translation_series(M):
    """Per-frame camera translation deltas [dx, dy] (legacy format used by the
    ball-trajectory code: reference position = pixel + cumsum(deltas))."""
    out = [[0.0, 0.0]]
    for i in range(1, len(M)):
        # where frame i's origin lands in reference coords, minus frame i-1's
        d = M[i][:2, 2] - M[i - 1][:2, 2]
        out.append([float(d[0]), float(d[1])])
    return out


def apply_h(H, pts):
    """Apply a 3x3 homography to an (N,2) array of points."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    hom = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return hom[:, :2] / hom[:, 2:3]

"""Pitch calibration: image pixels -> pitch meters, per frame.

Three sources, best first:

1. Keypoint model (models/pitch.pt, a YOLO-pose model detecting the 32
   standard pitch landmarks — the roboflow/sports layout). A homography is
   fitted with RANSAC on every `every`-th frame that shows ≥4 confident
   landmarks; frames in between use the nearest good keyframe carried over
   by the camera-motion chain. Gives ABSOLUTE pitch coordinates
   (x: 0..105 along the length, y: 0..68 across), valid for any video.

2. Manual 4-point calibration (config `manual_calibration`), defined on the
   reference frame (frame 0). Gives RELATIVE metric coordinates: true
   meters, but the origin is wherever the 4 points were picked.

3. Nothing: meters are estimated from player height (an upright player's
   box is ~1.85 m tall), fitted per frame as a linear function of image y
   to account for perspective. Approximate, but zoom-invariant — far
   better than fixed pixel thresholds.
"""

import cv2
import numpy as np

from .camera_motion import apply_h

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
PLAYER_BOX_HEIGHT_M = 1.85


def pitch_keypoints(length=PITCH_LENGTH, width=PITCH_WIDTH):
    """The 32 landmarks in roboflow/sports order, in meters."""
    pbw, pbl = 40.32, 16.5      # penalty box width / length
    gbw, gbl = 18.32, 5.5       # goal box
    ccr, psd = 9.15, 11.0       # centre circle radius, penalty spot
    L, W = length, width
    return np.array([
        (0, 0), (0, (W - pbw) / 2), (0, (W - gbw) / 2), (0, (W + gbw) / 2),
        (0, (W + pbw) / 2), (0, W),
        (gbl, (W - gbw) / 2), (gbl, (W + gbw) / 2),
        (psd, W / 2),
        (pbl, (W - pbw) / 2), (pbl, (W - gbw) / 2), (pbl, (W + gbw) / 2),
        (pbl, (W + pbw) / 2),
        (L / 2, 0), (L / 2, W / 2 - ccr), (L / 2, W / 2 + ccr), (L / 2, W),
        (L - pbl, (W - pbw) / 2), (L - pbl, (W - gbw) / 2),
        (L - pbl, (W + gbw) / 2), (L - pbl, (W + pbw) / 2),
        (L - psd, W / 2),
        (L - gbl, (W - gbw) / 2), (L - gbl, (W + gbw) / 2),
        (L, 0), (L, (W - pbw) / 2), (L, (W - gbw) / 2), (L, (W + gbw) / 2),
        (L, (W + pbw) / 2), (L, W),
        (L / 2 - ccr, W / 2), (L / 2 + ccr, W / 2),
    ], dtype=np.float64)


def keypoint_calibration(frames, model_path, motion, every=10, conf=0.5,
                         min_points=4, max_reproj_m=1.5, imgsz=640,
                         device=None):
    """{frame: G} where G maps REFERENCE-frame pixels -> pitch meters.

    Each keyframe's image->pitch homography H is converted to the reference
    frame (G = H @ inv(M[fn])) so any frame i can use G @ M[i].
    """
    from ultralytics import YOLO
    model = YOLO(model_path)
    target = pitch_keypoints()
    out = {}
    idx = list(range(0, len(frames), every))
    for start in range(0, len(idx), 16):
        batch_idx = idx[start:start + 16]
        results = model.predict([frames[i] for i in batch_idx], imgsz=imgsz,
                                verbose=False, device=device)
        for fn, r in zip(batch_idx, results):
            if r.keypoints is None or r.keypoints.data.shape[0] == 0:
                continue
            kp = r.keypoints.data[0].cpu().numpy()   # (32, 3): x, y, conf
            if kp.shape[0] != len(target):
                continue
            good = kp[:, 2] >= conf
            if good.sum() < min_points:
                continue
            src = kp[good, :2].astype(np.float64)
            dst = target[good]
            H, inl = cv2.findHomography(src, dst, cv2.RANSAC, max_reproj_m)
            if H is None or inl is None or inl.sum() < min_points:
                continue
            err = np.linalg.norm(apply_h(H, src[inl.ravel() == 1])
                                 - dst[inl.ravel() == 1], axis=1).mean()
            if err > max_reproj_m:
                continue
            out[fn] = H @ np.linalg.inv(motion[fn])
    return out


def manual_calibration(pixel_pts, pitch_pts):
    """Single reference-frame homography from 4+ hand-picked correspondences."""
    G, _ = cv2.findHomography(np.asarray(pixel_pts, np.float64),
                              np.asarray(pitch_pts, np.float64))
    return {0: G}

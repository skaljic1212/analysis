import cv2
import numpy as np

from geometry import Geometry, apply_h, estimate_camera_motion, pitch_keypoints


def _textured(seed=0, h=360, w=640):
    rng = np.random.default_rng(seed)
    img = (rng.random((h // 8, w // 8)) * 255).astype(np.uint8)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_camera_motion_recovers_pan_and_zoom():
    base = _textured()
    h, w = base.shape[:2]
    frames = [base]
    # frame 1: pan 12 px right; frame 2: additionally zoom 1.1 about center
    A1 = np.float32([[1, 0, -12], [0, 1, 0]])
    f1 = cv2.warpAffine(base, A1, (w, h), borderMode=cv2.BORDER_REFLECT)
    S = cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1.1)
    f2 = cv2.warpAffine(f1, S, (w, h), borderMode=cv2.BORDER_REFLECT)
    frames += [f1, f2]
    M = estimate_camera_motion(frames, scale=1.0)
    # a point in frame 1 maps back to frame 0 shifted by +12 px
    p = apply_h(M[1], [[300, 200]])[0]
    assert np.allclose(p, [312, 200], atol=1.0)
    # frame 2 zoom: scale of the chained transform ≈ 1/1.1
    s = np.hypot(M[2][0, 0], M[2][1, 0])
    assert abs(s - 1 / 1.1) < 0.02


def test_pitch_keypoints_layout():
    kp = pitch_keypoints()
    assert kp.shape == (32, 2)
    assert kp[:, 0].min() == 0 and kp[:, 0].max() == 105
    assert kp[:, 1].min() == 0 and kp[:, 1].max() == 68
    # penalty spots are 11 m from each goal line, centred
    assert tuple(kp[8]) == (11, 34) and tuple(kp[21]) == (94, 34)


def test_geometry_distance_with_calibration():
    # reference pixels -> meters: 10 px per meter
    G = np.diag([0.1, 0.1, 1.0])
    geo = Geometry([np.eye(3)] * 3, {0: G}, absolute=True)
    assert abs(geo.dist_m(1, (0, 0), (30, 40)) - 5.0) < 1e-6
    assert np.allclose(geo.to_pitch(2, [[100, 50]])[0], [10, 5])


def test_height_based_scale_follows_perspective():
    # players further away (smaller y) are shorter on screen
    frame = {}
    for i, y in enumerate([200, 300, 400, 500, 600, 700, 800]):
        hgt = 0.1 * y          # box height grows with y
        frame[i] = {'bbox': [100 * i, y - hgt, 100 * i + hgt / 3, y]}
    geo = Geometry([np.eye(3)], None, player_tracks=[frame])
    near, far = geo.px_per_m(0, 800), geo.px_per_m(0, 200)
    assert near > 3 * far
    assert abs(near - 80 / 1.85) < 1.0

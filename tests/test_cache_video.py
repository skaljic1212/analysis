import cv2
import numpy as np

from utils import StageCache, VideoSource, file_fingerprint


def _make_video(path, n=12, w=64, h=48):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 25, (w, h))
    for i in range(n):
        f = np.zeros((h, w, 3), np.uint8)
        f[:, :, 0] = i * 20  # frame index encoded in blue channel
        out.write(f)
    out.release()


def test_fingerprint_changes_with_content(tmp_path):
    a, b = tmp_path / 'a.bin', tmp_path / 'b.bin'
    a.write_bytes(b'x' * 1000)
    b.write_bytes(b'x' * 999 + b'y')
    assert file_fingerprint(str(a)) != file_fingerprint(str(b))
    c = tmp_path / 'c.bin'
    c.write_bytes(b'x' * 1000)
    assert file_fingerprint(str(a)) == file_fingerprint(str(c))


def test_cache_paths_depend_on_video_and_params(tmp_path):
    v1, v2 = tmp_path / 'v1.mp4', tmp_path / 'v2.mp4'
    _make_video(v1)
    _make_video(v2, n=13)
    c1 = StageCache(str(v1), root=str(tmp_path / 'stubs'))
    c2 = StageCache(str(v2), root=str(tmp_path / 'stubs'))
    assert c1.dir != c2.dir
    assert c1.path('tracks', imgsz=640) != c1.path('tracks', imgsz=1280)
    p = c1.path('x', k=1)
    c1.save(p, {'a': 1})
    assert c1.load(p) == {'a': 1}
    assert StageCache(str(v1), root=str(tmp_path / 'stubs'),
                      enabled=False).load(p) is None


def test_video_source_random_and_sequential_access(tmp_path):
    v = tmp_path / 'v.mp4'
    _make_video(v)
    src = VideoSource(str(v), cache_size=3)
    assert len(src) == 12
    blue = lambda f: int(round(f[..., 0].mean() / 20))  # noqa: E731
    assert [blue(f) for f in src[2:5]] == [2, 3, 4]
    assert blue(src[9]) == 9 and blue(src[1]) == 1 and blue(src[-1]) == 11
    assert sum(1 for _ in src) == 12

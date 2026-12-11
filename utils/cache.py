"""Content-addressed cache paths.

Every cached stage result lives under stubs/<video-stem>_<video-hash>/ and its
file name also carries a hash of whatever else determines it (model weights,
parameters). Changing the video, the detector or a parameter therefore
produces a new cache file instead of silently loading results computed for
something else — the old fixed names (track_stubs_v3.pkl, ...) loaded the
sample clip's tracks onto ANY video.
"""

import hashlib
import json
import os
import pickle

_CHUNK = 4 * 1024 * 1024


def file_fingerprint(path):
    """Fast content hash: size + first/middle/last 4 MB. Stable across
    copies/renames, changes when the content changes."""
    if path is None or not os.path.exists(path):
        return "none"
    size = os.path.getsize(path)
    h = hashlib.sha1(str(size).encode())
    with open(path, 'rb') as f:
        for off in (0, max(0, size // 2 - _CHUNK // 2), max(0, size - _CHUNK)):
            f.seek(off)
            h.update(f.read(_CHUNK))
    return h.hexdigest()[:12]


class StageCache:
    def __init__(self, video_path, root='stubs', enabled=True):
        stem = os.path.splitext(os.path.basename(video_path))[0]
        self.dir = os.path.join(root, f"{stem}_{file_fingerprint(video_path)}")
        self.enabled = enabled
        os.makedirs(self.dir, exist_ok=True)

    def path(self, stage, **deps):
        """Cache file for `stage`; deps (paths are fingerprinted, other values
        JSON-encoded) select the variant."""
        if not deps:
            return os.path.join(self.dir, f"{stage}.pkl")
        parts = {}
        for k, v in sorted(deps.items()):
            if isinstance(v, str) and (v.endswith('.pt') or v.endswith('.pth')):
                parts[k] = file_fingerprint(v)
            else:
                parts[k] = v
        key = hashlib.sha1(json.dumps(parts, sort_keys=True,
                                      default=str).encode()).hexdigest()[:10]
        return os.path.join(self.dir, f"{stage}_{key}.pkl")

    def load(self, path):
        if self.enabled and path and os.path.exists(path):
            with open(path, 'rb') as f:
                return pickle.load(f)
        return None

    def save(self, path, obj):
        if path:
            with open(path, 'wb') as f:
                pickle.dump(obj, f)

"""Video I/O.

`VideoSource` replaces "decode the whole clip into a Python list": it behaves
like a read-only list of frames (len, indexing, slicing, iteration) but
decodes on demand and keeps only a small LRU cache in RAM. Sequential access
(the common case: detection batches, drawing) never seeks; random access
(gap searches around the ball) seeks once and then reads forward.

Memory is therefore O(cache_size) instead of O(video length), which is what
made full halves impossible before (750 1080p frames ≈ 4.6 GB).
"""

from collections import OrderedDict

import cv2


class VideoSource:
    def __init__(self, path, cache_size=64):
        self.path = path
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path}")
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 25.0)
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # CAP_PROP_FRAME_COUNT is an estimate for some containers; verify the
        # tail is decodable and trim if not.
        self._len = self._verify_length(n)
        self._next = None          # index the decoder will return next
        self._cache = OrderedDict()
        self._cache_size = cache_size

    def _verify_length(self, n):
        while n > 0:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, n - 1)
            ok, _ = self._cap.read()
            if ok:
                break
            n -= 1
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return n

    @property
    def shape(self):
        return (self.height, self.width, 3)

    def __len__(self):
        return self._len

    def _read(self, i):
        if self._next != i:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = self._cap.read()
        if not ok:
            raise IndexError(f"frame {i} could not be decoded")
        self._next = i + 1
        return frame

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(self._len))]
        if i < 0:
            i += self._len
        if not 0 <= i < self._len:
            raise IndexError(i)
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        frame = self._read(i)
        self._cache[i] = frame
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return frame

    def __iter__(self):
        for i in range(self._len):
            yield self[i]

    def close(self):
        self._cap.release()


def read_video(video_path):
    """Lazy frame sequence (kept for backwards compatibility)."""
    return VideoSource(video_path)


def stream_draw_save(video_path, draw_fn, output_video_path, fps=25):
    """Re-decode the source frame-by-frame, draw on each via draw_fn(frame, i),
    write it, and discard it. Never holds the whole video in RAM.
    mp4v/.mp4 because QuickTime stutters on XVID/.avi; fps = the source's."""
    cap = cv2.VideoCapture(video_path)
    out = None
    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = draw_fn(frame, i)
        if out is None:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_video_path, fourcc, fps,
                                  (frame.shape[1], frame.shape[0]))
        out.write(frame)
        i += 1
    cap.release()
    if out is not None:
        out.release()

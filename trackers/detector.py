"""Detector backends behind one interface.

The pipeline calls `.predict(frames, conf=, iou=, imgsz=, device=, verbose=)`
and reads `result.names`, `result.boxes` (xyxy / cls / conf) — the Ultralytics
Results interface. YOLO models (v5u/v8/11/26, *.pt) are used as-is; RF-DETR
checkpoints (*.pth) are wrapped so they look the same.
"""

import numpy as np


def load_detector(path):
    if path.endswith('.pth'):
        return RFDETRDetector(path)
    from ultralytics import YOLO
    return YOLO(path)


class _Box:
    __slots__ = ('xyxy', 'cls', 'conf')

    def __init__(self, xyxy, cls, conf):
        self.xyxy = np.asarray([xyxy], dtype=float)
        self.cls = int(cls)
        self.conf = float(conf)


class _Result:
    """Minimal stand-in for ultralytics.engine.results.Results."""

    def __init__(self, detections, names):
        self.names = names
        self.sv = detections  # supervision.Detections, used directly by ByteTrack
        self.boxes = [_Box(b, c, s) for b, c, s in
                      zip(detections.xyxy, detections.class_id,
                          detections.confidence)]


class RFDETRDetector:
    """RF-DETR (pip install rfdetr) with the Ultralytics predict interface.

    Class names come from the checkpoint (`model.class_names`); Roboflow COCO
    exports often carry an extra super-category, so ids are re-mapped by
    NAME when the detections provide it.
    """

    is_rfdetr = True

    def __init__(self, path):
        import rfdetr
        # Architecture size from the file name (rf-detr-nano.pth,
        # rfdetr_large_football.pth, ...); default Medium.
        cls = rfdetr.RFDETRMedium
        low = str(path).lower()
        for key, name in (('nano', 'RFDETRNano'), ('small', 'RFDETRSmall'),
                          ('large', 'RFDETRLarge'), ('base', 'RFDETRBase')):
            if key in low:
                cls = getattr(rfdetr, name, cls)
                break
        self.model = cls(pretrain_weights=path)
        names = list(getattr(self.model, 'class_names', []) or [])
        self.names = {i: n for i, n in enumerate(names)}
        self._inv = {n: i for i, n in self.names.items()}

    def predict(self, frames, conf=0.25, iou=0.5, imgsz=None, device=None,
                verbose=False):
        if isinstance(frames, np.ndarray) and frames.ndim == 3:
            frames = [frames]
        rgb = [f[:, :, ::-1].copy() for f in frames]
        dets = self.model.predict(rgb, threshold=conf)
        if not isinstance(dets, list):
            dets = [dets]
        out = []
        for d in dets:
            names_col = d.data.get('class_name') if d.data else None
            if names_col is not None:
                d.class_id = np.array([self._inv.get(n, -1) for n in names_col],
                                      dtype=int)
                d = d[d.class_id >= 0]
            d = d.with_nms(threshold=iou, class_agnostic=False) \
                if len(d) else d
            out.append(_Result(d, self.names))
        return out

    def track(self, *a, **k):
        raise NotImplementedError("BoT-SORT needs an Ultralytics model; use "
                                  "--tracker bytetrack with RF-DETR")


def to_supervision(result):
    """supervision.Detections for either backend."""
    import supervision as sv
    if hasattr(result, 'sv'):
        return result.sv
    return sv.Detections.from_ultralytics(result)


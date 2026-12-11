"""Train the player/goalkeeper/referee/ball detector at 1280 px.

The old model (models/best.pt) is YOLOv5x trained at 640 px but run at
1280 px — a train/inference resolution mismatch on a large, slow
architecture. Train a modern detector at the resolution it will be used at:

    export ROBOFLOW_API_KEY=...            # your own key
    # YOLO26 — drop-in for this pipeline (same Ultralytics API), fastest on CPU
    python training/train_detector.py yolo --model yolo26m.pt --epochs 100
    # RF-DETR — best accuracy per millisecond on a GPU (pip install rfdetr)
    python training/train_detector.py rfdetr --size medium --epochs 50

Then run:  python main.py --detector runs/.../best.pt     (YOLO)
           python main.py --detector output/checkpoint_best_total.pth  (RF-DETR)

Use a GPU (Colab T4 is enough): 100 epochs at 1280 px take ~1-2 h there and
days on a laptop CPU.

Dataset: Roboflow "football-players-detection" (classes: ball, goalkeeper,
player, referee). Add your own failure frames with
tools/export_ball_dataset.py to improve the ball class further.
"""

import argparse
import os

WORKSPACE = "roboflow-jvuqo"
PROJECT = "football-players-detection-3zvbc"


def download(fmt, version):
    from roboflow import Roboflow
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise SystemExit("Set ROBOFLOW_API_KEY (your own Roboflow key)")
    rf = Roboflow(api_key=key)
    return rf.workspace(WORKSPACE).project(PROJECT).version(version).download(fmt)


def train_yolo(a):
    from ultralytics import YOLO
    ds = download("yolov8", a.version)
    model = YOLO(a.model)
    model.train(data=os.path.join(ds.location, "data.yaml"), epochs=a.epochs,
                imgsz=a.imgsz, batch=a.batch, device=a.device,
                # small objects: keep mosaic, avoid aggressive scale-down
                mosaic=1.0, scale=0.3, close_mosaic=10, patience=30)
    metrics = model.val(imgsz=a.imgsz)
    print("val mAP50-95:", metrics.box.map, " ball AP50:",
          metrics.box.ap50[list(model.names.values()).index("ball")])


def train_rfdetr(a):
    import rfdetr
    cls = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium",
           "large": "RFDETRLarge"}[a.size]
    ds = download("coco", a.version)
    # RF-DETR needs a resolution divisible by its patch grid (multiple of 32)
    res = a.imgsz - a.imgsz % 32
    model = getattr(rfdetr, cls)(resolution=res)
    model.train(dataset_dir=ds.location, epochs=a.epochs, batch_size=a.batch,
                grad_accum_steps=max(1, 16 // a.batch), lr=1e-4,
                output_dir=a.output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="arch", required=True)
    y = sub.add_parser("yolo")
    y.add_argument("--model", default="yolo26m.pt")
    r = sub.add_parser("rfdetr")
    r.add_argument("--size", default="medium",
                   choices=["nano", "small", "medium", "large"])
    r.add_argument("--output", default="output")
    for p in (y, r):
        p.add_argument("--epochs", type=int, default=100)
        p.add_argument("--imgsz", type=int, default=1280)
        p.add_argument("--batch", type=int, default=8)
        p.add_argument("--version", type=int, default=1)
        p.add_argument("--device", default=None)
    a = ap.parse_args()
    (train_yolo if a.arch == "yolo" else train_rfdetr)(a)

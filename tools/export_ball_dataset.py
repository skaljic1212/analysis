"""Export a self-labelled YOLO ball dataset from a pipeline run.

The detector improves most when trained on its own failures. After
`python main.py`, this writes:

  ball_dataset/images/auto/*.jpg + labels/auto/*.txt
      frames where the selected ball trajectory has a REAL detection
      (physics-consistent, so far more trustworthy than raw detections)
  ball_dataset/images/review/*.jpg
      frames where the ball was missed (interpolated or lost): draw the box
      by hand (CVAT / Roboflow / labelImg), then merge with the training set
      of training/train_detector.py

    python tools/export_ball_dataset.py --run output_videos \
        --video input_videos/08fd33_4.mp4 --every 2
"""

import argparse
import os
import pickle

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='output_videos')
    ap.add_argument('--video', default='input_videos/08fd33_4.mp4')
    ap.add_argument('--out', default='ball_dataset')
    ap.add_argument('--every', type=int, default=2,
                    help='take every N-th auto-labelled frame (they are '
                         'highly correlated)')
    ap.add_argument('--class-id', type=int, default=0)
    a = ap.parse_args()

    with open(os.path.join(a.run, 'tracks.pkl'), 'rb') as f:
        tracks = pickle.load(f)
    for sub in ('images/auto', 'labels/auto', 'images/review'):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)

    stem = os.path.splitext(os.path.basename(a.video))[0]
    cap = cv2.VideoCapture(a.video)
    n_auto = n_review = 0
    for fn, frame_ball in enumerate(tracks['ball']):
        ok, img = cap.read()
        if not ok:
            break
        b = frame_ball.get(1)
        if b is None:
            continue
        name = f"{stem}_{fn:06d}"
        if b.get('detected') and not b.get('lost'):
            if fn % a.every:
                continue
            h, w = img.shape[:2]
            x1, y1, x2, y2 = b['bbox']
            cv2.imwrite(os.path.join(a.out, 'images/auto', name + '.jpg'), img)
            with open(os.path.join(a.out, 'labels/auto', name + '.txt'), 'w') as f:
                f.write(f"{a.class_id} {(x1 + x2) / 2 / w:.6f} "
                        f"{(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} "
                        f"{(y2 - y1) / h:.6f}\n")
            n_auto += 1
        else:
            cv2.imwrite(os.path.join(a.out, 'images/review', name + '.jpg'), img)
            n_review += 1
    print(f"{n_auto} auto-labelled frames, {n_review} failure frames to label "
          f"by hand -> {a.out}/")


if __name__ == '__main__':
    main()

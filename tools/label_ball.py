"""Click-to-label the ball, frame by frame, for tools/evaluate.py.

    python tools/label_ball.py input_videos/08fd33_4.mp4 gt/08fd33_4/ball.csv --every 5

Keys:  left click = ball here (advances)   n / space = ball not visible
       b = back one step                    q = save and quit
Existing labels are loaded, so labelling can be resumed. Labelling every 5th
frame of a 30 s clip takes ~10 minutes and is enough for a solid estimate.
"""

import argparse
import csv
import os

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video')
    ap.add_argument('out')
    ap.add_argument('--every', type=int, default=5)
    a = ap.parse_args()

    labels = {}
    if os.path.exists(a.out):
        with open(a.out) as f:
            for r in csv.DictReader(f):
                labels[int(r['frame'])] = (None if r['x'] == ''
                                           else (float(r['x']), float(r['y'])))
    cap = cv2.VideoCapture(a.video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    todo = list(range(0, n, a.every))
    i = next((k for k, fr in enumerate(todo) if fr not in labels), 0)
    click = {}

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            click['p'] = (x * 2, y * 2)   # window shows half resolution

    cv2.namedWindow('label', cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback('label', on_mouse)
    while 0 <= i < len(todo):
        fr = todo[i]
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, img = cap.read()
        if not ok:
            break
        view = cv2.resize(img, None, fx=0.5, fy=0.5)
        if labels.get(fr):
            x, y = labels[fr]
            cv2.circle(view, (int(x / 2), int(y / 2)), 8, (0, 255, 0), 2)
        cv2.putText(view, f"frame {fr} ({i + 1}/{len(todo)})", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow('label', view)
        click.clear()
        while True:
            k = cv2.waitKey(30) & 0xFF
            if 'p' in click:
                labels[fr] = click['p']
                i += 1
                break
            if k in (ord('n'), ord(' ')):
                labels[fr] = None
                i += 1
                break
            if k == ord('b'):
                i = max(0, i - 1)
                break
            if k == ord('q'):
                i = -1
                break
    cv2.destroyAllWindows()
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as f:
        f.write("frame,x,y\n")
        for fr in sorted(labels):
            p = labels[fr]
            f.write(f"{fr},{'' if p is None else p[0]},{'' if p is None else p[1]}\n")
    print(f"saved {len(labels)} labels to {a.out}")


if __name__ == '__main__':
    main()

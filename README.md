<div align="center">

# ⚽ Cosinus United

### Football Video Analysis & Player Rating Using Computer Vision

_Practical Application of AI (PAAI) — University of Sarajevo_

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-Ultralytics-00FFFF?logo=yolo&logoColor=black)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

<div align="center">

![Project Poster](poster/poster.png)

</div>

---

## 🎯 Overview

**Cosinus United** is a complete, end-to-end computer vision system that turns a raw football match clip into **structured match intelligence**: every player tracked with a stable shirt number, both teams identified, the ball followed through occlusion and motion blur, every pass / duel / dribble detected — and finally a **per-player rating exported to Excel**, graded with professional scouting categories.

> 🥅 **Goal:** Replace hours of manual match analysis with one command — `python main.py` — that produces an annotated video and a ready-to-use player rating sheet.

<div align="center">

![Annotated output](assets/annotated_frame.jpg)

_Annotated output — team-colored ellipses with stable numbers (white team 1–12, blue team 13–24), referees unnumbered, ball marker in green, triangle over the player in possession._

</div>

---

## ✨ Key Features

| Feature                  | Description                                                                                                      |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| **Detection + Tracking** | Fine-tuned YOLO at 1280px + ByteTrack, with stub caching for instant reruns                                      |
| **Team Assignment**      | SigLIP vision embeddings + KMeans, collision-aware voting, automatic goalkeeper correction                       |
| **Stable Identities**    | Ghost-track removal, collision ID-swap repair, fragment merging — numbers persist for scoring                    |
| **Ball Trajectory**      | Full candidate sets, penalty-spot blacklist, physics-gated path selection, template + optical-flow tracking, tiled re-detection |
| **Event Detection**      | Passes (short/long/through), challenges, pressure, interceptions, link-up play, dribbles                         |
| **Player Ratings**       | A-style accumulated grades (+/− per action) and a role-normalized 0–10 rating, exported to **Excel**             |
| **Tactical Map**         | Top-down formation chart of average player positions, goalkeeper-anchored self-calibration                       |
| **Manual Overrides**     | `team_overrides.json` — fix any team assignment by hand, applied on top of everything                            |
| **Match Data Export**    | Per-frame possession, team ball control %, definitive player→team roster (JSON)                                  |

---

## 🚀 Quick Start

```bash
# 1. Install pinned dependencies (Python 3.10+)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Download models + sample clip (Google Drive, via gdown)
./tools/download_assets.sh

# 3. Run the full pipeline on the sample clip
python main.py

# ... or on any other broadcast clip, with any option
python main.py --video input_videos/my_match.mp4 --tracker botsort --device mps
python main.py --help
```

Every heavy stage is cached under `stubs/<video>_<content-hash>/`, and each
cache file name also encodes the model weights and parameters it depends on.
A different video, detector or setting therefore gets fresh results, never
another run's leftovers. The sample clip's caches ship with the repo, so the
first run takes about 1–2 minutes. A new video pays the detection cost once.

### 📥 Large files (GitHub size limits) — fetched by `tools/download_assets.sh`

| File                                      | Size   | Link                                                                                               |
| ----------------------------------------- | ------ | -------------------------------------------------------------------------------------------------- |
| `models/best.pt` — player/ref/ball YOLO   | 186 MB | [Google Drive](https://drive.google.com/file/d/1BahaQ-U5Wxkmz9xcK5NRn4koFpV-tbya/view?usp=sharing) |
| `models/ball.pt` — dedicated ball YOLO    | 23 MB  | [Google Drive](https://drive.google.com/file/d/1aDfTlM0zz4jMxbvkIx3Ro3PLZjRzhLZT/view?usp=sharing) |
| `models/pitch.pt` — 32 pitch keypoints    | 134 MB | from [roboflow/sports](https://github.com/roboflow/sports) (MIT)                                    |
| `input_videos/08fd33_4.mp4` — sample clip | 19 MB  | [Google Drive](https://drive.google.com/file/d/1S80r2fIoa7ZjSjPaWZqK3G5RcZ4tek8H/view?usp=sharing) |

### 📦 Outputs (in `--output-dir`, default `output_videos/`)

| File                         | Content                                                                    |
| ---------------------------- | -------------------------------------------------------------------------- |
| `output_video.mp4`           | annotated match video                                                      |
| `player_ratings.xlsx`        | **Ratings** sheet (with a confidence label) + **Events** audit sheet       |
| `player_ratings.csv`         | ratings table as CSV (+ `player_ratings_events.csv`)                       |
| `team_ball_control.json`     | possession %, loose-ball %, and the team in possession for each frame (0 = nobody) |
| `team_roster_final.json`     | definitive player number → team mapping                                    |
| `player_map.png`             | average-position formation map in real pitch coordinates                   |
| `players_mot.txt`, `ball.csv`| machine-readable predictions for `tools/evaluate.py`                       |

---

## 🔬 Pipeline

```
input video (decoded lazily — RAM no longer grows with clip length)
   ├─ 1. Detect + track ......... YOLO @1280px + ByteTrack or BoT-SORT+ReID [cached]
   ├─ 2. Camera motion .......... RANSAC similarity per frame (pan, tilt,
   │                              ZOOM), players masked                     [cached]
   ├─ 3. Team assignment ........ SigLIP embeddings + KMeans,
   │                              collision-aware voting                    [cached]
   ├─ 4. Track stabilization .... ghost dedup · ID-swap repair · fragment
   │                              merging — thresholds in BODY HEIGHTS,
   │                              positions compared in the reference frame
   ├─ 5. Geometry ............... pitch keypoint model → homography per
   │                              keyframe, chained through camera motion →
   │                              every position in real pitch meters       [cached]
   ├─ 6. Goalkeepers ............ deepest-on-pitch detection + deepest-
   │                              defender goal-ownership vote (pitch x)
   ├─ 7. Renumbering + overrides  team 1 → 1-12, team 2 → 13-24; team_overrides.json
   ├─ 8. Ball trajectory ........ candidates → blacklist → DP path →
   │                              zoomed/tiled/template/optical-flow recovery;
   │                              gaps > 2 s marked "lost", not invented   [cached]
   ├─ 9. Events & ratings ....... possession → events → grades → Excel
   │                              (all thresholds in meters and seconds)
   └─ 10. Render ................ smoothed ellipses → output video + map
```

**Geometry is the backbone.** Each stage asks `geometry.Geometry` where things are in meters. It never compares raw pixels, so the same thresholds work at any zoom level, camera angle, frame rate or video. If `models/pitch.pt` is missing, it falls back to a manual 4-point calibration (`settings.py`). If that's missing too, it estimates meters from player height: an upright player's box is about 1.85 m, fitted per frame as a function of image y to account for perspective.

### 💡 Key Insight — trackers lie, post-processing fixes them

Three problems no off-the-shelf tracker solves out of the box, and how we solved them:

- **The penalty spot out-scores the ball.** YOLO regularly gives the painted spot _higher confidence_ than the real ball. Keeping only the best detection per frame loses the ball permanently — so we keep **all** candidates and select the physically consistent path through them with dynamic programming.
- **Colliding players swap identities.** ByteTrack hands each player the other's ID after a collision. We detect the mirrored mid-track team flips and swap the underlying track data back — each number stays on one player for the whole match.
- **Goalkeepers fool jersey clustering.** Keepers wear different colors than their own team, so color/embedding methods always misassign them. Instead, the deepest outfield player at each goal (the offside rule guarantees that's a defender) votes for which team owns that goal.

<div align="center">

![Ball tracking](assets/ball_tracking.jpg)

_The ball marker stays locked through chases. 713 of 750 frames are real detections; the rest are momentum-predicted and anchored to players' feet._

</div>

---

## 📊 Results (sample clip, 750 frames)

| Metric                       |  Naive baseline   |                 Final system                 |
| ---------------------------- | :---------------: | :------------------------------------------: |
| Real ball detections         |     377 / 750     |             **713 / 750 (95%)**              |
| Longest ball blind-spot      |     80 frames     |             **9 frames (~⅓ s)**              |
| Trajectory jumps > 80 px     |        15+        |                    **0**                     |
| Frames stuck on penalty spot |       many        |                    **0**                     |
| Player identities            | 98 fragmented IDs | **23 stable IDs** (11 + 12, one known split) |
| Referees                     | mixed into teams  |         **3, correctly unnumbered**          |
| Team assignment flicker      |     constant      |   **zero** (one team per player per match)   |
| Pitch calibration            | 4 hand-picked pts |  **75 keyframes, 100% of players on pitch**  |
| Camera motion                | largest-feature px |      **pan + tilt + zoom (RANSAC)**         |

<div align="center">

![Ball coverage by stage](assets/ball_coverage.png)

_Each pipeline stage recovers more of the ball. Naive best-per-frame filtering finds it in 50% of frames; the previous version reached 89% (figure). With correct camera-motion compensation, the trajectory selector now reaches 95% real detections._

</div>

Team ball control on the sample clip: **58.8% vs 41.2%** of possessed time. For 28% of the clip the ball is loose, in the air or unknown, and those frames are no longer credited to whoever touched it last. There are 15 detected events, each auditable in the Excel **Events** sheet with its frame number and timestamp. The previous pixel-based version reported 26 events. The new thresholds are in meters, and pass length is measured from passer to receiver. Use `tools/evaluate.py` against hand labels to decide which version is closer to the truth.

<div align="center">

![Average player positions](assets/player_map.png)

_Average player positions in real pitch coordinates, from the pitch keypoint calibration. Keepers 1 and 13 sit at their own goals without any manual anchoring._

</div>

<div align="center">

![Possession timeline](assets/possession_timeline.png)

_Possession over time: white dominates the opening build-up and blue takes over mid-clip. Yellow marks loose or unknown ball._

</div>

---

## 🏅 Player Rating System

Every action earns an A-style grade in 0.5 steps — good actions add, bad subtract, one action can combine categories (professional scouting methodology):

| Category             |    Grade    | Detected as                                  |
| -------------------- | :---------: | -------------------------------------------- |
| Short pass           |    +0.5     | completed pass < 13 m (passer → receiver)    |
| Long pass            |    +1.0     | completed pass ≥ 13 m                        |
| Through ball         |    +1.5     | ≥ 12 m forward gain toward the opponent goal |
| Under pressure       |    +0.5     | bonus — opponent at the ball during the pass |
| Failed pass          | −0.5 / −1.0 | possession lost via a traveled ball          |
| Intercept            |    +1.0     | cutting that pass out (always standalone)    |
| Challenge won / lost | +1.0 / −0.5 | close-range duel (scrambles merge into one)  |
| Won in own third     |    +0.5     | bonus — defensive-zone ball win              |
| Pressure             |    +0.5     | forcing the holder into an error             |
| Close control        |    +0.5     | clean reception kept under pressure          |
| Link up              |    +1.0     | receive under pressure + quick lay-off       |
| Dribble / att 1v1    |    +1.0     | carrying the ball ≥ ~8 m in one spell        |
| Pace (sprint)        |    +0.25    | > 20 km/h sustained                          |

The **0–10 rating** normalizes per-minute rates (points, pass accuracy, challenge win rate, distance, sprints) **within role groups**: GK, defender, midfielder or attacker, inferred from average depth on the pitch. Keepers are never compared to strikers.

**Small samples are handled honestly.** With *n* graded actions, the rating keeps only *n / (n + 6)* of its distance from a neutral 5.0. A single won challenge in 30 seconds can no longer produce a 7.6. Each row also carries a **Confidence** label (low / medium / high, from actions and minutes) and the unshrunk rating for reference. On a 30-second clip every player is "low" confidence, which is the truthful answer.

<div align="center">

![Player ratings](assets/player_ratings.png)

_Final ratings for the sample clip — every bar traces back to graded, frame-stamped events in the Excel sheet._

</div>

> ⚙️ Every grade value, weight, and threshold lives in [`player_rating/config.py`](player_rating/config.py). Run `python main.py --debug` to print every event with its frame number for manual verification.

### 🔧 Fixing mistakes by hand

[`team_overrides.json`](team_overrides.json) is applied last and wins over everything:

```json
{
  "player_teams": { "17": 1 }, // force player 17 (video number) to team 1 (white; 2 = blue)
  "swap_goalkeepers": true // flip both keepers at once
}
```

---

## 📁 Project Structure

```
analysis/
├── main.py                        ← pipeline orchestration
├── settings.py                    ← all run options (CLI: python main.py --help)
├── geometry/
│   ├── camera_motion.py           ← pan/tilt/zoom per frame (RANSAC similarity)
│   ├── pitch.py                   ← pitch keypoint / manual calibration
│   └── geometry.py                ← pixels → pitch meters, distances, scale
├── trackers/
│   ├── tracker.py                 ← detection, ByteTrack / BoT-SORT, ball trajectory, drawing
│   ├── detector.py                ← YOLO (*.pt) and RF-DETR (*.pth) backends
│   ├── botsort_reid.yaml          ← BoT-SORT + appearance ReID config
│   └── track_stabilizer.py        ← dedup, swap-fix, merging, renumbering
├── team_assigner/                 ← SigLIP/color teams, roster, goalkeepers
├── player_rating/                 ← possession, events, movement, ratings, export
├── pitch_map/                     ← top-down formation map
├── speed_and_distance_estimator/  ← per-player speed & distance (real fps)
├── tools/
│   ├── download_assets.sh         ← fetch models + sample clip
│   ├── evaluate.py                ← score against hand-labelled ground truth
│   ├── label_ball.py              ← click-to-label ball ground truth
│   └── export_ball_dataset.py     ← self-labelled ball dataset for fine-tuning
├── training/
│   ├── train_detector.py          ← YOLO26 / RF-DETR training at 1280 px
│   └── football_training_yolo_v5.ipynb  ← original training notebook
├── tests/                         ← pytest unit tests (python -m pytest)
├── utils/                         ← lazy VideoSource, content-hashed cache
└── stubs/                         ← cached computation (ships with repo)
```

---

## 📏 Measuring Accuracy

The numbers above are the pipeline measuring itself. To measure against reality, label 2–3 clips once:

```bash
python tools/label_ball.py input_videos/08fd33_4.mp4 gt/08fd33_4/ball.csv --every 5   # ~10 min
# players: annotate in CVAT, export "MOT 1.1" → gt/08fd33_4/players_mot.txt
# events:  gt/08fd33_4/events.csv with columns frame,category
python tools/evaluate.py --gt-ball gt/08fd33_4/ball.csv \
    --gt-players gt/08fd33_4/players_mot.txt --gt-events gt/08fd33_4/events.csv
```

This reports ball recall and precision, MOTA, IDF1 and ID switches, and per-category event precision and recall. Rerun it after every change so you know whether the change actually helped.

## 🎯 Better Detectors

`models/best.pt` is YOLOv5x trained at 640 px but run at 1280 px. That resolution mismatch is on a large, slow architecture. `training/train_detector.py` retrains at 1280 px with:

- **YOLO26** (`yolo26m.pt`): a drop-in replacement for the Ultralytics API, NMS-free, and the fastest on CPU
- **RF-DETR** (`pip install rfdetr`): the best COCO accuracy per millisecond on GPU (Medium is about 54.7 AP at about 4.4 ms on a T4). `.pth` checkpoints load automatically through `trackers/detector.py`.

Train on a GPU (a Colab T4 is enough), then run `python main.py --detector <weights>`. Feed the detector its own failures with `tools/export_ball_dataset.py`.

---

## 🧭 Conclusions & Future Work

**What we learned:**

- **Post-processing beats raw model power.** Candidate selection, physics gating and targeted re-detection recover most of the ball that a single best-per-frame detection loses.
- **Identity is the hard part.** Detection is easy. Keeping number 17 on the same person through collisions and occlusion is where the engineering goes.
- **Geometry first.** Pixel thresholds silently break when the camera zooms. Converting everything to pitch meters made the analysis independent of the camera.
- **Domain priors are free accuracy.** The offside rule identifies goalkeepers, momentum predicts the hidden ball, and a hidden ball is usually at someone's feet.

**Known limits / next steps:**

- Ball height is not estimated: a lofted ball projects onto the ground plane, which mostly keeps it from counting as "at someone's feet", but passes in the air are measured as ground distance.
- Re-identification after long absences (a player off screen for more than about 2.5 s) still creates a new ID. Jersey-number OCR would fix it.
- Shots, saves and aerial duels need goal and ball-height context.

---

## 📚 References & Sources

- **Match clip & training data:** [DFL Bundesliga Data Shootout](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout) (Kaggle) — the sample clip (`08fd33_4.mp4`) and the footage used to fine-tune `models/best.pt` (see [`training/`](training/))
- **Detection:** [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) — object detection framework; custom model fine-tuned for players, referees and ball
- **Tracking:** Zhang et al., [_ByteTrack: Multi-Object Tracking by Associating Every Detection Box_](https://arxiv.org/abs/2110.06864) (ECCV 2022), via the [supervision](https://github.com/roboflow/supervision) library
- **Team classification:** Zhai et al., [_Sigmoid Loss for Language Image Pre-Training_](https://arxiv.org/abs/2303.15343) (SigLIP, ICCV 2023), via Hugging Face [transformers](https://github.com/huggingface/transformers)
- **Base pipeline:** [abdullahtarek/football_analysis](https://github.com/abdullahtarek/football_analysis) — starting-point tutorial for detection/tracking/homography, since heavily extended (track stabilization, ball trajectory system, goalkeeper logic, player ratings are original work)
- **Rating methodology:** professional scouting categorization and grading instructions (team-internal documents)

---

## 👥 Contributors

| Name              | GitHub                                           |
| ----------------- | ------------------------------------------------ |
| **Tarik Škaljić** | [@skaljic1212](https://github.com/skaljic1212)   |
| **Adin Smajović** | [@asmajovic2](https://github.com/asmajovic2)     |
| **Harun Avdić**   | [@harun-avdic](https://github.com/harun-avdic)   |
| **Hamza Bektaš**  | [@hbektas1-web](https://github.com/hbektas1-web) |

<div align="center">

_Practical Application of AI · University of Sarajevo · 2026._

</div>

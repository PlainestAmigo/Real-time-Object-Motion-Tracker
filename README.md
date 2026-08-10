# Real-time Object / Motion Tracker

Tracks moving objects in a webcam feed or a video file, assigns each one a
persistent ID, and writes out an annotated video plus a full trajectory log.

Two detection backends:

| backend | how it works | needs | good for |
|---|---|---|---|
| `motion` (default) | MOG2 background subtraction → morphology → contours | nothing beyond OpenCV | fixed cameras: security feeds, doorways, traffic |
| `yolo` | pre-trained YOLOv8 object detection | `pip install ultralytics` | knowing *what* things are; handheld / moving cameras |

Both feed the same tracker, so the outputs are identical in shape either way.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

OpenCV wheels lag new Python releases — if `pip install opencv-python` fails,
use Python 3.11 or 3.12.

## Run

```bash
# webcam with a live preview window
python main.py --source 0 --display

# a video file
python main.py --source clip.mp4 --name myclip

# no video handy? generate a synthetic one
python make_sample_video.py sample.mp4
python main.py --source sample.mp4 --name sample

# YOLO, people and cars only
pip install ultralytics
python main.py --source clip.mp4 --backend yolo --classes person car
```

Press `q` or `Esc` to stop a preview window; `Ctrl-C` also exits cleanly and
still writes every output for the frames processed so far.

## Outputs

Everything lands in `output/<name>/`:

```
annotated.mp4      boxes, IDs, fading motion trails, stats HUD
trajectories.csv   one row per (frame, track) observation
summary.json       per-track lifetime, distance, speed, full path
paths.png          every trajectory drawn on one canvas
```

`trajectories.csv` columns:

```
frame, timestamp_s, track_id, label, score,
x1, y1, x2, y2, cx, cy, width, height
```

It streams to disk as the run progresses, so it stays valid even if you
interrupt a long job. Loading it is one line:

```python
import pandas as pd
df = pd.read_csv("output/run/trajectories.csv")
df.groupby("track_id").size()              # how long each object was visible
df[df.track_id == 3][["frame", "cx", "cy"]]  # one object's path
```

`summary.json` adds derived per-track stats — `duration_s`, `distance_px`,
`avg_speed_px_per_s`, `start_xy`/`end_xy` — plus run metadata (source, backend,
frames processed, throughput).

## How the tracking works

Detection alone gives you unlabeled boxes per frame. Turning those into
*trajectories* means answering "is this the same object as last frame?", which
is what `tracker/tracking.py` does. It is SORT-like but has no dependencies
beyond NumPy:

1. **Predict.** Each track holds a smoothed constant-velocity estimate of its
   centroid, so its box is shifted forward one step before matching. A fast
   object still overlaps itself.
2. **Score.** Every (track, detection) pair gets `0.7 × IoU + 0.3 × closeness`.
   The distance term matters because background-subtraction boxes breathe in
   size frame to frame, and raw IoU alone drops matches it shouldn't.
3. **Match** greedily, highest score first, each track and detection used once.
4. **Birth / death.** Unmatched detections start tentative tracks, promoted to
   confirmed after `--min-hits` frames (this is what filters out one-frame noise
   blobs). Unmatched tracks survive `--max-age` frames before retiring, which
   carries an ID through a brief occlusion.

Track IDs are never reused, so an ID in the CSV always means one object.

## Tuning

Background subtraction is sensitive to the scene. If results look wrong:

| symptom | try |
|---|---|
| noise blobs everywhere | raise `--min-area`, raise `--mog-var-threshold` |
| real objects missed | lower `--min-area`, lower `--mog-var-threshold` |
| one object splits into two IDs | raise `--max-age`, raise `--max-distance` |
| IDs swap when objects cross | lower `--max-distance`, raise `--iou` |
| flickering short-lived tracks | raise `--min-hits` |
| too slow | lower `--resize-width`, raise `--stride` |

`--show-mask` insets the live foreground mask into the video, which makes it
obvious whether a problem is in detection or in tracking.

Full flag list: `python main.py --help`.

## Layout

```
main.py                  entry point
make_sample_video.py     synthetic test clip generator
tracker/
  detectors.py           MotionDetector, YoloDetector, shared Detection type
  tracking.py            MultiObjectTracker, Track, IoU matching
  annotate.py            boxes, trails, HUD, per-ID colors
  trajectories.py        CSV streaming, JSON summary, path plot
  pipeline.py            the capture → detect → track → annotate → log loop
  cli.py                 argument parsing
```

## Limits

- `motion` needs a mostly-static camera. On a moving one the whole frame reads
  as foreground — use `--backend yolo` there.
- Matching is greedy, not Hungarian. It is faster and near-identical in
  practice at these object counts, but a globally-optimal assignment would
  handle dense crowds better.
- Speeds are in **pixels** per second. Converting to real-world units needs
  camera calibration or a known reference length in the scene.

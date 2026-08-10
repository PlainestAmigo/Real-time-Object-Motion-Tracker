"""The capture -> detect -> track -> annotate -> log loop."""

from __future__ import annotations

import time
from pathlib import Path

import cv2

from . import annotate
from .detectors import MotionDetector, build_detector
from .tracking import MultiObjectTracker
from .trajectories import TrajectoryLog, write_path_plot, write_summary


def open_source(source: str) -> tuple[cv2.VideoCapture, bool]:
    """Open a webcam index or a video file. Returns (capture, is_live)."""
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
        is_live = True
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"No such video file: {source}")
        cap = cv2.VideoCapture(str(path))
        is_live = False

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open source {source!r}. For a webcam, check that no other "
            "app is using it and that camera permission is granted."
        )
    return cap, is_live


def _writer_for(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    # mp4v is the codec that ships with every opencv-python wheel.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")
    return writer


def run(args) -> dict:
    """Run the tracker to completion. Returns the summary payload."""
    cap, is_live = open_source(args.source)
    detector = build_detector(args)

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = source_fps if source_fps and source_fps > 1 else 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    if is_live:
        total_frames = None

    tracker = MultiObjectTracker(
        iou_threshold=args.iou,
        max_age=args.max_age,
        min_hits=args.min_hits,
        max_distance=args.max_distance,
        # Every motion blob carries the same label, so label matching is a no-op
        # there; for YOLO it stops a car ID from hopping onto an adjacent person.
        match_labels=args.backend == "yolo",
    )

    outdir = Path(args.outdir)
    video_path = outdir / args.name / "annotated.mp4"
    csv_path = outdir / args.name / "trajectories.csv"
    json_path = outdir / args.name / "summary.json"
    plot_path = outdir / args.name / "paths.png"

    writer: cv2.VideoWriter | None = None
    log = TrajectoryLog(csv_path)
    frame_index = 0
    processed = 0
    started = time.time()
    smoothed_fps = 0.0
    width = height = 0
    interrupted = False

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1

            if args.stride > 1 and (frame_index - 1) % args.stride:
                continue
            if args.max_frames and processed >= args.max_frames:
                break

            if args.resize_width and frame.shape[1] > args.resize_width:
                scale = args.resize_width / frame.shape[1]
                frame = cv2.resize(
                    frame, (args.resize_width, int(round(frame.shape[0] * scale)))
                )

            height, width = frame.shape[:2]
            tick = time.time()

            detections = detector(frame)
            timestamp = frame_index / fps
            active = tracker.update(detections, frame_index, timestamp)
            log.log(active, frame_index, timestamp)

            instant = 1.0 / max(1e-6, time.time() - tick)
            smoothed_fps = instant if processed == 0 else 0.9 * smoothed_fps + 0.1 * instant

            canvas = annotate.draw_tracks(
                frame, active, trail_length=args.trail, show_score=not args.no_score
            )
            annotate.draw_hud(
                canvas,
                frame_index,
                total_frames,
                len(active),
                tracker._next_id - 1,
                smoothed_fps,
                args.backend,
            )
            if args.show_mask and isinstance(detector, MotionDetector):
                preview = annotate.mask_preview(detector.last_mask, width // 4, height // 4)
                canvas[10 : 10 + preview.shape[0], width - preview.shape[1] - 10 : width - 10] = preview

            if not args.no_video:
                if writer is None:
                    out_fps = fps / args.stride if args.stride > 1 else fps
                    writer = _writer_for(video_path, out_fps, (width, height))
                writer.write(canvas)

            if args.display:
                cv2.imshow("tracker  (q or ESC to quit)", canvas)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    interrupted = True
                    break

            processed += 1
            if not args.quiet and processed % 50 == 0:
                suffix = f"/{total_frames}" if total_frames else ""
                print(
                    f"  frame {frame_index}{suffix} | active {len(active)} "
                    f"| ids {tracker._next_id - 1} | {smoothed_fps:.1f} fps",
                    flush=True,
                )
    except KeyboardInterrupt:
        interrupted = True
        if not args.quiet:
            print("\n  interrupted - flushing results collected so far")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        log.close()
        if args.display:
            cv2.destroyAllWindows()

    elapsed = time.time() - started
    tracks = tracker.all_tracks()
    meta = {
        "source": args.source,
        "backend": args.backend,
        "frames_read": frame_index,
        "frames_processed": processed,
        "frame_size": [width, height],
        "source_fps": round(fps, 2),
        "processing_fps": round(processed / elapsed, 2) if elapsed > 0 else 0.0,
        "elapsed_s": round(elapsed, 2),
        "interrupted": interrupted,
        "observations_logged": log.rows_written,
    }
    payload = write_summary(json_path, tracks, fps, meta)

    plotted = 0
    if width and height:
        plotted = write_path_plot(plot_path, tracks, width, height)

    if not args.quiet:
        print(f"\nProcessed {processed} frames in {elapsed:.1f}s "
              f"({meta['processing_fps']} fps)")
        print(f"Tracked {payload['track_count']} objects: {payload['label_counts']}")
        print("\nOutputs:")
        if not args.no_video:
            print(f"  video    {video_path}")
        print(f"  csv      {csv_path}  ({log.rows_written} observations)")
        print(f"  summary  {json_path}")
        if plotted:
            print(f"  paths    {plot_path}  ({plotted} trajectories)")

    return payload

"""Command line interface."""

from __future__ import annotations

import argparse
import sys

from .pipeline import run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="track",
        description="Real-time object/motion tracker: annotated video + trajectory logs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  python main.py --source 0 --display              # webcam, live preview
  python main.py --source clip.mp4                 # video file, motion backend
  python main.py --source clip.mp4 --backend yolo --classes person car
  python main.py --source 0 --backend yolo --weights yolov8s.pt --display
""",
    )

    io = parser.add_argument_group("input / output")
    io.add_argument(
        "--source",
        default="0",
        help="webcam index (e.g. 0) or path to a video file. default: 0",
    )
    io.add_argument("--outdir", default="output", help="output directory. default: output")
    io.add_argument("--name", default="run", help="subfolder name for this run. default: run")
    io.add_argument("--display", action="store_true", help="show a live preview window")
    io.add_argument("--no-video", action="store_true", help="skip writing annotated.mp4")
    io.add_argument("--quiet", action="store_true", help="suppress progress output")

    detect = parser.add_argument_group("detection")
    detect.add_argument(
        "--backend",
        choices=["motion", "yolo"],
        default="motion",
        help="motion = background subtraction (no extra deps); yolo = ultralytics",
    )
    detect.add_argument(
        "--min-area", type=int, default=800, help="motion: min blob area in px. default: 800"
    )
    detect.add_argument("--mog-history", type=int, default=500, help="motion: MOG2 history")
    detect.add_argument(
        "--mog-var-threshold", type=float, default=32.0, help="motion: MOG2 variance threshold"
    )
    detect.add_argument(
        "--show-mask", action="store_true", help="motion: inset the foreground mask"
    )
    detect.add_argument("--weights", default="yolov8n.pt", help="yolo: weights file")
    detect.add_argument("--conf", type=float, default=0.35, help="yolo: confidence threshold")
    detect.add_argument("--imgsz", type=int, default=640, help="yolo: inference image size")
    detect.add_argument(
        "--classes", nargs="+", help="yolo: keep only these class names, e.g. person car"
    )
    detect.add_argument("--device", help="yolo: cpu, mps, or cuda device index")

    track = parser.add_argument_group("tracking")
    track.add_argument("--iou", type=float, default=0.2, help="min IoU to match. default: 0.2")
    track.add_argument(
        "--max-age", type=int, default=20, help="frames to keep an unmatched track. default: 20"
    )
    track.add_argument(
        "--min-hits", type=int, default=3, help="matches before a track is confirmed. default: 3"
    )
    track.add_argument(
        "--max-distance", type=float, default=90.0, help="fallback match radius in px"
    )
    track.add_argument("--trail", type=int, default=64, help="trail length in points. default: 64")
    track.add_argument("--no-score", action="store_true", help="hide scores in box labels")

    perf = parser.add_argument_group("performance")
    perf.add_argument(
        "--resize-width", type=int, default=960, help="downscale wide frames. 0 disables"
    )
    perf.add_argument("--stride", type=int, default=1, help="process every Nth frame. default: 1")
    perf.add_argument("--max-frames", type=int, help="stop after N processed frames")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.stride < 1:
        print("error: --stride must be >= 1", file=sys.stderr)
        return 2
    try:
        run(args)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0

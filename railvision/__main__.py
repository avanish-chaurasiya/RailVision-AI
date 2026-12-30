"""Command-line entry point: python -m railvision --help."""
import argparse
import json
from math import isfinite
from pathlib import Path

from .core import DEFAULT_CLASSES, DEFAULT_ZONE, parse_zone
from .pipeline import run_video


def parse_classes(value: str):
    if value.strip().casefold() == "all":
        return None
    classes = frozenset(item.strip().casefold() for item in value.split(",") if item.strip())
    if not classes:
        raise argparse.ArgumentTypeError("Specify comma-separated model labels or 'all'")
    return classes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="RailVision AI: offline, research-only video obstacle detection. NOT a railway safety system.")
    parser.add_argument("--source", required=True, type=Path, help="Local recorded input video")
    parser.add_argument("--output-dir", required=True, type=Path, help="New run directory (must not exist)")
    parser.add_argument("--weights", default="yolo11n.pt", help="Trusted detection model; default COCO weights download on first use")
    parser.add_argument("--classes", type=parse_classes, default=DEFAULT_CLASSES, help="Comma-separated model labels or all; default human/animal/vehicle COCO subset")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default=None, help="0 for first CUDA GPU, cpu for CPU, default automatic")
    parser.add_argument("--zone", type=parse_zone, default=DEFAULT_ZONE, help="Normalized image polygon x,y;x,y;... (quote in shell)")
    parser.add_argument("--speed-kmh", type=float, default=40.0, help="Simulated speed ONLY; 0 suppresses advisories, not detections")
    parser.add_argument("--max-frames", type=int, default=None, help="Limit processed frames for a smoke test")
    args = parser.parse_args(argv)
    if not isfinite(args.confidence) or not 0 < args.confidence <= 1:
        parser.error("--confidence must be in (0,1]")
    if args.image_size <= 0 or args.image_size % 32:
        parser.error("--image-size must be a positive multiple of 32")
    if not isfinite(args.speed_kmh) or args.speed_kmh < 0:
        parser.error("--speed-kmh must be finite and nonnegative")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    try:
        summary = run_video(args.source, args.output_dir, weights=args.weights, classes=args.classes,
            confidence=args.confidence, image_size=args.image_size, device=args.device, zone=args.zone,
            speed_kmh=args.speed_kmh, max_frames=args.max_frames)
    except Exception as exc:
        parser.exit(1, f"RailVision run failed: {exc}\nCheck run.log if a run directory was created.\n")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if summary["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())

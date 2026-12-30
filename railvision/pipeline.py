"""Run the offline prototype on a recorded video; no locomotive interfaces."""
import logging
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Callable

from .core import Polygon, assess
from .detector import YoloDetector
from .reporting import RunReport, write_summary


def annotate(frame, observations, zone: Polygon, speed_kmh: float):
    import cv2
    import numpy as np

    h, w = frame.shape[:2]
    points = np.array([(round(x * (w - 1)), round(y * (h - 1))) for x, y in zone], dtype=np.int32)
    view = frame.copy()
    overlay = view.copy()
    cv2.fillPoly(overlay, [points], (0, 100, 200))
    cv2.addWeighted(overlay, 0.18, view, 0.82, 0, view)
    cv2.polylines(view, [points], True, (0, 165, 255), 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for detection, assessment in observations:
        x1, y1, x2, y2 = map(round, detection.xyxy)
        color = (0, 0, 255) if assessment.advisory else (0, 165, 255) if assessment.in_zone else (255, 180, 30)
        cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
        cv2.circle(view, ((x1 + x2) // 2, y2), 4, color, -1)
        text = f"{detection.label} {detection.confidence:.2f}"
        if assessment.advisory:
            text += " ADVISORY"
        cv2.putText(view, text, (x1, max(16, y1 - 6)), font, 0.5, color, 2, cv2.LINE_AA)
    advisories = sum(a.advisory for _, a in observations)
    status = (f"ADVISORY: {advisories} object(s) in demo zone" if advisories else
              "Stopped (simulated): advisories suppressed" if speed_kmh == 0 else "No advisory this frame - NOT clearance")
    cv2.rectangle(view, (0, 0), (w, min(58, h)), (25, 25, 25), -1)
    scale = max(0.35, min(0.65, w / 1100))
    cv2.putText(view, f"OFFLINE DEMO | Simulated speed {speed_kmh:g} km/h", (8, 17), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(view, status, (8, 37), font, scale, (90, 100, 255) if advisories else (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(view, "Illustrative zone - not calibrated", (8, 52), font, scale * .8, (0, 165, 255), 1, cv2.LINE_AA)
    return view


def run_video(source: Path, output: Path, *, weights: str, classes: frozenset[str] | None,
              confidence: float, image_size: int, device: str | None, zone: Polygon,
              speed_kmh: float, max_frames: int | None = None,
              detector_factory: Callable = YoloDetector) -> dict:
    """Process every decoded frame up to max_frames (if specified). Output must be new."""
    if not source.is_file():
        raise FileNotFoundError(f"Video not found: {source}")
    output.mkdir(parents=True, exist_ok=False)
    logger = logging.getLogger(f"railvision.run.{id(output)}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.FileHandler(output / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    report = RunReport(output)
    capture = writer = None
    details = {"source_name": source.name, "weights": weights, "confidence_threshold": confidence,
               "image_size": image_size, "device_requested": device or "auto", "classes": sorted(classes) if classes is not None else "all",
               "simulated_speed_kmh": speed_kmh, "zone_normalized": zone, "max_frames": max_frames,
               "zone_kind": "manual image-plane polygon; not a measured 2.5 m corridor", "safety": "offline prototype only"}
    end_reason = "error"
    try:
        import cv2
        logger.info("Starting offline run. Input: %s", source.name)
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise RuntimeError("Unable to open input video")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not isfinite(fps) or fps <= 0:
            raise RuntimeError("Input video lacks valid FPS; re-encode to a constant-frame-rate video")
        reported = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        details.update(input_fps=fps, reported_frame_count=int(reported) if isfinite(reported) and reported > 0 else None,
                       timestamp_note="Nominal frame index / FPS; variable-frame-rate timestamps may differ")
        success, frame = capture.read()
        if not success or frame is None:
            raise RuntimeError("No decodable video frames")
        h, w = frame.shape[:2]
        if h < 2 or w < 2 or w % 2 or h % 2:
            raise RuntimeError("Input must have even width and height >= 2; re-encode before processing")
        details.update(width=w, height=h)
        writer = cv2.VideoWriter(str(output / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError("Unable to create output video; check codec and storage")
        detector = detector_factory(weights, classes, confidence, image_size, device)
        logger.info("Startup checks passed: video decoder, output writer, detector initialization")
        with report:
            while success and frame is not None:
                if frame.shape[:2] != (h, w):
                    raise RuntimeError("Frame dimensions changed mid-stream")
                index = report.frames
                start = perf_counter()
                detections = detector.detect(frame)
                elapsed = (perf_counter() - start) * 1000
                observations = [(d, assess(d, w, h, zone, speed_kmh)) for d in detections]
                writer.write(annotate(frame, observations, zone, speed_kmh))
                report.record(index, index / fps, observations, speed_kmh, elapsed)
                if report.frames % 100 == 0:
                    logger.info("Processed %d frames", report.frames)
                if max_frames is not None and report.frames >= max_frames:
                    end_reason = "max_frames_reached"
                    break
                success, frame = capture.read()
            else:
                end_reason = "decoder_stopped"
        writer.release()
        writer = None
        if not (output / "annotated.mp4").is_file() or (output / "annotated.mp4").stat().st_size == 0:
            raise RuntimeError("No video output was written")
        reported_count = details["reported_frame_count"]
        status = "partial" if end_reason == "decoder_stopped" and reported_count and report.frames < reported_count else "completed"
        if status == "partial":
            logger.warning("Decoder stopped before the container's reported frame count; outputs may be incomplete")
        payload = {**details, **report.summary(), "status": status, "end_reason": end_reason}
        write_summary(output, payload)
        logger.info("Run %s: %d frames, %d advisory observations", status, report.frames, report.advisory_observations)
        return payload
    except BaseException as exc:
        logger.exception("Run failed; outputs may be incomplete")
        write_summary(output, {**details, **report.summary(), "status": "failed", "end_reason": "error", "error_type": type(exc).__name__})
        raise
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        logger.removeHandler(handler)
        handler.close()

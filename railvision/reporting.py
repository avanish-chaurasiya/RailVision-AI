"""Per-run structured logs. Counts are frame observations, not unique incidents."""
import csv
import json
from collections import Counter
from pathlib import Path

DETECTION_FIELDS = ["frame", "video_time_s", "label", "category", "confidence", "x1", "y1", "x2", "y2", "in_demo_zone", "advisory", "simulated_speed_kmh"]
FRAME_FIELDS = ["frame", "video_time_s", "detections", "in_demo_zone", "advisories", "inference_ms"]


class RunReport:
    def __init__(self, directory: Path):
        self.directory = directory
        self.frames = 0
        self.detections = Counter()
        self.zone_observations = 0
        self.advisory_observations = 0
        self.frames_with_advisory = 0
        self.inference_ms = 0.0

    def __enter__(self):
        self.detection_file = (self.directory / "detections.csv").open("w", newline="", encoding="utf-8")
        try:
            self.frame_file = (self.directory / "frames.csv").open("w", newline="", encoding="utf-8")
        except Exception:
            self.detection_file.close()
            raise
        self.detection_writer = csv.writer(self.detection_file)
        self.frame_writer = csv.writer(self.frame_file)
        self.detection_writer.writerow(DETECTION_FIELDS)
        self.frame_writer.writerow(FRAME_FIELDS)
        return self

    def record(self, frame: int, video_time: float, observations: list, speed: float, inference_ms: float):
        zone_count = sum(a.in_zone for _, a in observations)
        advisory_count = sum(a.advisory for _, a in observations)
        for detection, assessment in observations:
            self.detections[detection.label] += 1
            self.detection_writer.writerow([frame, round(video_time, 6), detection.label, assessment.category,
                round(detection.confidence, 4), *(round(v, 2) for v in detection.xyxy),
                int(assessment.in_zone), int(assessment.advisory), speed])
        self.frame_writer.writerow([frame, round(video_time, 6), len(observations), zone_count, advisory_count, round(inference_ms, 3)])
        self.frames += 1
        self.zone_observations += zone_count
        self.advisory_observations += advisory_count
        self.frames_with_advisory += bool(advisory_count)
        self.inference_ms += inference_ms

    def summary(self):
        return {"frames_processed": self.frames, "detection_observations": sum(self.detections.values()),
                "observations_by_label": dict(sorted(self.detections.items())),
                "in_zone_observations": self.zone_observations, "advisory_observations": self.advisory_observations,
                "frames_with_advisory": self.frames_with_advisory,
                "mean_model_call_ms": round(self.inference_ms / self.frames, 3) if self.frames else None,
                "count_note": "Repeated detections across frames are counted separately; no object tracking or ground truth."}

    def __exit__(self, *exc):
        self.detection_file.close()
        self.frame_file.close()


def write_summary(directory: Path, payload: dict):
    temporary = directory / "summary.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(directory / "summary.json")

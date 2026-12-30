"""Codec integration smoke test with a deterministic fake detector, no weights/network."""
from pathlib import Path
import tempfile
import unittest

from railvision.core import DEFAULT_CLASSES, DEFAULT_ZONE, Detection
from railvision.pipeline import run_video

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


class FakeDetector:
    def __init__(self, *args):
        pass

    def detect(self, frame):
        return [Detection("person", .9, (140, 100, 180, 195))]


class PipelineValidationTests(unittest.TestCase):
    def test_missing_source(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "result"
            with self.assertRaises(FileNotFoundError):
                run_video(Path(folder)/"missing.mp4", output, weights="unused", classes=DEFAULT_CLASSES,
                          confidence=.25, image_size=640, device="cpu", zone=DEFAULT_ZONE, speed_kmh=0)
            self.assertFalse(output.exists())


@unittest.skipIf(cv2 is None, "OpenCV unavailable; install requirements.txt for codec smoke test")
class PipelineCodecTests(unittest.TestCase):
    def test_video_outputs_and_zero_speed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "test.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
            if not writer.isOpened():
                self.skipTest("MP4 codec unavailable")
            for _ in range(3):
                writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
            writer.release()
            for speed in (0, 40):
                output = root / f"run_{speed}"
                kwargs = dict(weights="unused", classes=DEFAULT_CLASSES, confidence=.25, image_size=640,
                              device="cpu", zone=DEFAULT_ZONE, speed_kmh=speed, max_frames=2, detector_factory=FakeDetector)
                summary = run_video(source, output, **kwargs)
                self.assertEqual(summary["status"], "completed")
                self.assertEqual(summary["frames_processed"], 2)
                self.assertEqual(summary["advisory_observations"], 2 if speed else 0)
                self.assertEqual(summary["in_zone_observations"], 2)
                for name in ("annotated.mp4", "detections.csv", "frames.csv", "summary.json", "run.log"):
                    self.assertGreater((output / name).stat().st_size, 0)
                capture = cv2.VideoCapture(str(output/"annotated.mp4"))
                self.assertTrue(capture.read()[0])
                capture.release()
                with self.assertRaises(FileExistsError):
                    run_video(source, output, **kwargs)

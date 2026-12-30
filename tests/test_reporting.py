import csv
import json
from pathlib import Path
import tempfile
import unittest
from railvision.core import DEFAULT_ZONE, Detection, assess
from railvision.reporting import RunReport, write_summary


class ReportTests(unittest.TestCase):
    def test_empty_frames_and_repeated_observations(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            detection = Detection("person", .9, (40, 40, 60, 85))
            assessment = assess(detection, 101, 101, DEFAULT_ZONE, 40)
            with RunReport(output) as report:
                report.record(0, 0, [], 40, 10)
                report.record(1, .1, [(detection, assessment)], 40, 20)
                report.record(2, .2, [(detection, assessment)], 40, 30)
                payload = report.summary()
            self.assertEqual(payload["frames_processed"], 3)
            self.assertEqual(payload["detection_observations"], 2)
            self.assertEqual(payload["advisory_observations"], 2)
            self.assertEqual(payload["frames_with_advisory"], 2)
            self.assertEqual(payload["mean_model_call_ms"], 20)
            with (output / "frames.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["detections"], "0")
            with (output / "detections.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["advisory"], "1")
            write_summary(output, {"status": "completed", **payload})
            self.assertEqual(json.loads((output / "summary.json").read_text())["status"], "completed")
            self.assertFalse((output / "summary.json.tmp").exists())

    def test_zero_frames_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(RunReport(Path(folder)).summary()["mean_model_call_ms"])

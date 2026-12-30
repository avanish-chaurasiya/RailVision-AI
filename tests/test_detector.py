"""Unit-test the prediction adapter contract without network or Ultralytics."""
import sys
import types
import unittest
from unittest.mock import patch
from railvision.detector import YoloDetector


class FakeTensor:
    def __init__(self, values):
        self.values = values
    def cpu(self):
        return self
    def tolist(self):
        return self.values


class FakeBoxes:
    xyxy = FakeTensor([[10, 15, 50, 90], [20, 20, 80, 65]])
    conf = FakeTensor([.9, .8])
    cls = FakeTensor([0, 1])
    def __len__(self):
        return 2


class FakeModel:
    task = "detect"
    names = {0: "person", 1: "debris"}
    def __init__(self, weights):
        self.weights = weights
    def predict(self, **kwargs):
        return [types.SimpleNamespace(boxes=FakeBoxes(), names=self.names)]


class ModelAdapterTests(unittest.TestCase):
    def test_model_label_filter_and_custom_classes(self):
        frame = types.SimpleNamespace(shape=(100, 100, 3))
        with patch.dict(sys.modules, {"ultralytics": types.SimpleNamespace(YOLO=FakeModel)}):
            detector = YoloDetector("fake.pt", frozenset({"person"}), .25, 640, "cpu")
            self.assertEqual([item.label for item in detector.detect(frame)], ["person"])
            custom = YoloDetector("fake.pt", None, .25, 640, "cpu")
            self.assertEqual([item.label for item in custom.detect(frame)], ["person", "debris"])
            with self.assertRaises(ValueError):
                YoloDetector("fake.pt", frozenset({"nonexistent"}), .25, 640, "cpu")

"""Adapter for an Ultralytics object-detection model."""
from .core import Detection


class YoloDetector:
    def __init__(self, weights: str, classes: frozenset[str] | None, confidence: float,
                 image_size: int, device: str | None):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        if self.model.task != "detect":
            raise ValueError("Provide object-detection weights, not segmentation/classification weights")
        self.classes = classes
        self.options = {"conf": confidence, "imgsz": image_size, "verbose": False}
        if device:
            self.options["device"] = device
        model_names = self.model.names
        labels = {str(name).casefold() for name in (model_names.values() if isinstance(model_names, dict) else model_names)}
        if classes is not None and not (classes & labels):
            raise ValueError("None of the selected labels exist in the model. Use --classes all for custom weights or specify exact labels.")

    def detect(self, frame) -> list[Detection]:
        result = self.model.predict(source=frame, **self.options)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        h, w = frame.shape[:2]
        detections = []
        for box, confidence, class_id in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist()):
            label = str(result.names[int(class_id)]).casefold()
            if self.classes is not None and label not in self.classes:
                continue
            x1, y1, x2, y2 = box
            xyxy = (max(0.0, min(x1, w - 1)), max(0.0, min(y1, h - 1)),
                    max(0.0, min(x2, w - 1)), max(0.0, min(y2, h - 1)))
            if xyxy[2] <= xyxy[0] or xyxy[3] <= xyxy[1]:
                continue
            detections.append(Detection(label, float(confidence), xyxy))
        return detections

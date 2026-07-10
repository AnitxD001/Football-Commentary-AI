"""
Module 2 - Vision Engine
Detects players and ball in each frame using a YOLO model.

Note on scope: the PRD lists referee / goalpost / penalty-box / pitch-line
detection as ideal targets. A COCO-pretrained model only gives us 'person'
and 'sports ball' out of the box (referees are indistinguishable from
players without a custom-trained jersey classifier, and pitch markings need
a dedicated segmentation model). Those are flagged as extension points in
README.md. This keeps the prototype honest and runnable today.
"""

from dataclasses import dataclass, field
from ultralytics import YOLO


@dataclass
class Detection:
    cls_id: int
    label: str
    conf: float
    xyxy: tuple  # (x1, y1, x2, y2)

    @property
    def center(self):
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class VisionEngine:
    def __init__(self, weights_path: str, conf_threshold: float = 0.35,
                 person_class_id: int = 0, ball_class_id: int = 32,
                 ball_conf_threshold: float = None, imgsz: int = 640):
        self.model = YOLO(weights_path)
        self.conf_threshold = conf_threshold
        self.ball_conf_threshold = ball_conf_threshold if ball_conf_threshold is not None else conf_threshold
        self.person_class_id = person_class_id
        self.ball_class_id = ball_class_id
        self.imgsz = imgsz
        # Only run inference on the classes we actually use -> faster.
        self.target_classes = [person_class_id, ball_class_id]

    def detect(self, image):
        """Run single-frame detection (no tracking IDs). Returns list[Detection]."""
        # Run inference at the lower (ball) threshold, then filter players
        # up to their own higher threshold in post-processing - ball misses
        # hurt event detection more than the occasional player false positive.
        low_conf = min(self.conf_threshold, self.ball_conf_threshold)
        results = self.model.predict(
            image,
            conf=low_conf,
            classes=self.target_classes,
            imgsz=self.imgsz,
            verbose=False,
        )
        return self._parse(results[0])

    def _parse(self, result):
        detections = []
        if result.boxes is None:
            return detections
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if cls_id == self.person_class_id and conf < self.conf_threshold:
                continue
            if cls_id == self.ball_class_id and conf < self.ball_conf_threshold:
                continue
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            label = "player" if cls_id == self.person_class_id else "ball"
            detections.append(Detection(cls_id, label, conf, (x1, y1, x2, y2)))
        return detections

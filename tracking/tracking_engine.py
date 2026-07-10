"""
Module 3 - Tracking Engine
Assigns persistent identities to players and the ball across frames using
ultralytics' built-in ByteTrack integration (model.track()).
"""

from dataclasses import dataclass
from collections import defaultdict, deque
from typing import Optional
from ultralytics import YOLO


@dataclass
class TrackedObject:
    track_id: int
    cls_id: int
    label: str          # "player" | "ball"
    conf: float
    xyxy: tuple

    @property
    def center(self):
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class TrackingEngine:
    """
    Wraps YOLO's persistent tracker. Also keeps short trajectory history per
    track_id so the event engine can compute velocity/direction.
    """

    def __init__(self, weights_path: str, tracker_cfg: str = "bytetrack.yaml",
                 conf_threshold: float = 0.35, person_class_id: int = 0,
                 ball_class_id: Optional[int] = 32, history_len: int = 8,
                 ball_conf_threshold: float = None, imgsz: int = 640):
        self.model = YOLO(weights_path)
        self.tracker_cfg = tracker_cfg
        self.conf_threshold = conf_threshold
        self.ball_conf_threshold = ball_conf_threshold if ball_conf_threshold is not None else conf_threshold
        self.person_class_id = person_class_id
        self.ball_class_id = ball_class_id
        self.imgsz = imgsz
        # ball_class_id=None -> track players only (use TiledBallDetector +
        # BallTracker separately for the ball instead - much better recall).
        self.target_classes = [person_class_id] if ball_class_id is None else [person_class_id, ball_class_id]
        self.history = defaultdict(lambda: deque(maxlen=history_len))

    def update(self, image):
        """Run tracking on one frame. Returns list[TrackedObject]."""
        if self.ball_class_id is None:
            low_conf = self.conf_threshold
        else:
            low_conf = min(self.conf_threshold, self.ball_conf_threshold)
        results = self.model.track(
            image,
            conf=low_conf,
            classes=self.target_classes,
            persist=True,
            tracker=self.tracker_cfg,
            imgsz=self.imgsz,
            verbose=False,
        )
        objs = self._parse(results[0])
        for o in objs:
            self.history[o.track_id].append(o.center)
        return objs

    def velocity(self, track_id):
        """Average per-frame (dx, dy) speed over recent history, or (0,0)."""
        pts = self.history.get(track_id)
        if not pts or len(pts) < 2:
            return (0.0, 0.0)
        dxs, dys = [], []
        pts = list(pts)
        for i in range(1, len(pts)):
            dxs.append(pts[i][0] - pts[i - 1][0])
            dys.append(pts[i][1] - pts[i - 1][1])
        return (sum(dxs) / len(dxs), sum(dys) / len(dys))

    def record_position(self, track_id, center):
        """Feed an externally-tracked object's position (e.g. the dedicated
        ball tracker) into this engine's velocity history, so event_engine's
        speed-based heuristics (shot detection) work uniformly for players
        and ball regardless of which tracker produced the position."""
        self.history[track_id].append(center)

    def _parse(self, result):
        objs = []
        if result.boxes is None or result.boxes.id is None:
            return objs
        ids = result.boxes.id.int().tolist()
        for i, box in enumerate(result.boxes):
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if cls_id == self.person_class_id and conf < self.conf_threshold:
                continue
            if self.ball_class_id is not None and cls_id == self.ball_class_id and conf < self.ball_conf_threshold:
                continue
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            label = "player" if cls_id == self.person_class_id else "ball"
            objs.append(TrackedObject(ids[i], cls_id, label, conf, (x1, y1, x2, y2)))
        return objs

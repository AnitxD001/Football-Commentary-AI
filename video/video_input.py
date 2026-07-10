"""
Module 1 - Video Input Engine
Reads an MP4, decodes frames, and yields synchronized (frame, timestamp, index) batches.
"""

import cv2
from dataclasses import dataclass


@dataclass
class Frame:
    image: "any"          # numpy BGR array
    index: int             # frame index in the source video
    timestamp: float        # seconds from start
    minute: int              # match minute (for display), assumes highlight starts at 0'


class VideoInputEngine:
    def __init__(self, path: str, sample_every_n_frames: int = 1, max_frames: int | None = None,
                 start_frame: int = 0, end_frame: int | None = None):
        self.path = path
        self.sample_every_n_frames = max(1, sample_every_n_frames)
        self.max_frames = max_frames
        self.start_frame = start_frame
        self.end_frame = end_frame

        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise FileNotFoundError(
                f"Could not open video at '{path}'. "
                f"Make sure the file exists (e.g. drop football_test.mp4 in the project root)."
            )

        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if start_frame:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    def frames(self):
        """Generator yielding Frame objects for sampled frames."""
        idx = self.start_frame - 1
        emitted = 0
        while True:
            ok, img = self.cap.read()
            if not ok:
                break
            idx += 1
            if self.end_frame is not None and idx >= self.end_frame:
                break
            if idx % self.sample_every_n_frames != 0:
                continue
            ts = idx / self.fps
            yield Frame(
                image=img,
                index=idx,
                timestamp=ts,
                minute=int(ts // 60),
            )
            emitted += 1
            if self.max_frames is not None and emitted >= self.max_frames:
                break
        self.cap.release()

    def close(self):
        if self.cap.isOpened():
            self.cap.release()

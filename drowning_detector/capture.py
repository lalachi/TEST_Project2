"""Frame capture using OpenCV / GStreamer (hardware decode on Jetson)."""
from __future__ import annotations

import cv2


class Capture:
    def __init__(self, source: str, width: int, height: int, fps: int):
        self.source = source
        pipeline = (
            f"uridecodebin uri={source} ! nvvidconv ! "
            f"video/x-raw,format=BGRx,width={width},height={height},framerate={fps}/1 ! "
            f"videoconvert ! video/x-raw,format=BGR ! appsink drop=1 max-buffers=1"
        )
        self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(source)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        self.cap.release()

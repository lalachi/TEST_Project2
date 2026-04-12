"""Frame capture using OpenCV / GStreamer (hardware decode on Jetson).

Supports:
  - RTSP streams:  rtsp://...
  - Video files:   /path/to/video.mp4
  - Webcam index:  0, 1, 2, ...  (or "webcam" / "webcam:0")
"""
from __future__ import annotations

import re

import cv2


def _parse_source(source: str):
    """Return (cv2 source, is_webcam).

    Accepts:
      "0", "1"           → webcam device index
      "webcam"           → default webcam (index 0)
      "webcam:2"         → webcam device index 2
      "rtsp://..."       → RTSP URL
      "/path/to/file"    → video file
    """
    s = str(source).strip()
    # "webcam" or "webcam:N"
    m = re.match(r"^webcam(?::(\d+))?$", s, re.IGNORECASE)
    if m:
        idx = int(m.group(1)) if m.group(1) else 0
        return idx, True
    # bare integer → webcam device index
    if s.isdigit():
        return int(s), True
    return s, False


class Capture:
    def __init__(self, source: str, width: int, height: int, fps: int):
        self.source = source
        parsed, is_webcam = _parse_source(source)

        if is_webcam:
            self.cap = cv2.VideoCapture(parsed)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        else:
            # Try GStreamer hardware pipeline first (Jetson)
            pipeline = (
                f"uridecodebin uri={parsed} ! nvvidconv ! "
                f"video/x-raw,format=BGRx,width={width},height={height},"
                f"framerate={fps}/1 ! "
                f"videoconvert ! video/x-raw,format=BGR ! "
                f"appsink drop=1 max-buffers=1"
            )
            self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(parsed)
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                self.cap.set(cv2.CAP_PROP_FPS, fps)

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        self.cap.release()

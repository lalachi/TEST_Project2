"""Dynamic waterline detection (MOG2 + Canny + Hough).

Returns the y-coordinate (in pixel space) of the dominant horizontal line on
the water surface. Updated every `update_interval` seconds.
"""
from __future__ import annotations

import time

import cv2
import numpy as np


class WaterlineDetector:
    def __init__(self, initial_y: int, update_interval: float = 30.0):
        self.y = initial_y
        self.update_interval = update_interval
        self._last_update = 0.0
        self._bg = cv2.createBackgroundSubtractorMOG2(history=300, detectShadows=False)

    def update(self, frame: np.ndarray) -> int:
        now = time.time()
        if now - self._last_update < self.update_interval:
            return self.y
        self._last_update = now

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._bg.apply(frame)
        edges = cv2.Canny(gray, 60, 150)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=120, minLineLength=200, maxLineGap=20
        )
        if lines is None:
            return self.y
        ys = []
        for x1, y1, x2, y2 in lines[:, 0, :]:
            if abs(y2 - y1) <= 5:  # nearly horizontal
                ys.append((y1 + y2) / 2)
        if ys:
            self.y = int(np.median(ys))
        return self.y

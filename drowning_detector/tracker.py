"""Lightweight ByteTrack-style multi-object tracker wrapper.

Maintains a per-track ring buffer of recent (bbox, keypoints, ts) for the
feature extractor. Falls back to a simple IoU tracker if supervision/ByteTrack
is not installed so unit tests can run on CPU.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Tuple

import numpy as np

from .detector import Detection

HISTORY_SECONDS = 10
MAX_HISTORY = HISTORY_SECONDS * 15  # 15 fps


@dataclass
class Track:
    track_id: int
    history: Deque[Tuple[float, np.ndarray, np.ndarray]] = field(
        default_factory=lambda: deque(maxlen=MAX_HISTORY)
    )
    last_seen: float = 0.0
    missed: int = 0

    def update(self, ts: float, bbox: np.ndarray, kps: np.ndarray) -> None:
        self.history.append((ts, bbox.copy(), kps.copy()))
        self.last_seen = ts
        self.missed = 0


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter + 1e-6
    return inter / union


class IoUTracker:
    def __init__(self, iou_thres: float = 0.3, max_missed: int = 30):
        self.iou_thres = iou_thres
        self.max_missed = max_missed
        self.tracks: Dict[int, Track] = {}
        self._next_id = 1

    def update(self, ts: float, dets: List[Detection]) -> List[Track]:
        unmatched = list(range(len(dets)))
        for tr in self.tracks.values():
            if not tr.history:
                continue
            best_iou, best_j = 0.0, -1
            last_bbox = tr.history[-1][1]
            for j in unmatched:
                v = _iou(last_bbox, dets[j].bbox)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= self.iou_thres and best_j >= 0:
                d = dets[best_j]
                tr.update(ts, d.bbox, d.keypoints)
                unmatched.remove(best_j)
            else:
                tr.missed += 1

        for j in unmatched:
            tid = self._next_id
            self._next_id += 1
            tr = Track(track_id=tid)
            tr.update(ts, dets[j].bbox, dets[j].keypoints)
            self.tracks[tid] = tr

        # prune
        dead = [tid for tid, tr in self.tracks.items() if tr.missed > self.max_missed]
        for tid in dead:
            del self.tracks[tid]
        return list(self.tracks.values())

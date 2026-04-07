"""YOLOv11-pose Nano person + keypoint detector.

Loads an Ultralytics YOLO pose model (TensorRT engine on Jetson, .pt fallback).
Returns a list of detections per frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np


KP_NAMES = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
    "l_wrist", "r_wrist", "l_hip", "r_hip",
    "l_knee", "r_knee", "l_ankle", "r_ankle",
]
KP_INDEX = {n: i for i, n in enumerate(KP_NAMES)}


@dataclass
class Detection:
    bbox: np.ndarray  # xyxy
    score: float
    keypoints: np.ndarray  # (17, 3) xy + conf


class PoseDetector:
    def __init__(self, model_path: str, conf: float = 0.35, iou: float = 0.5):
        from ultralytics import YOLO  # lazy import
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        # CLAHE on L channel to suppress water reflections.
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    def infer(self, frame: np.ndarray) -> List[Detection]:
        frame = self._preprocess(frame)
        results = self.model.predict(frame, conf=self.conf, iou=self.iou, verbose=False)
        dets: List[Detection] = []
        for r in results:
            if r.boxes is None or r.keypoints is None:
                continue
            boxes = r.boxes.xyxy.cpu().numpy()
            scores = r.boxes.conf.cpu().numpy()
            kps = r.keypoints.data.cpu().numpy()  # (n, 17, 3)
            for b, s, k in zip(boxes, scores, kps):
                dets.append(Detection(bbox=b, score=float(s), keypoints=k))
        return dets

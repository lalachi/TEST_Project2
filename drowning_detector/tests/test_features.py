"""Smoke tests for feature extraction and fusion (no model needed)."""
from __future__ import annotations

import time

import numpy as np

from drowning_detector.features import FeatureExtractor, Stage
from drowning_detector.fusion import AlertLevel, FusionEngine
from drowning_detector.tracker import Track

CFG = {
    "weights": [0.30, 0.20, 0.30, 0.20],
    "immobility_seconds": 20,
    "vertical_angle_deg": 60,
    "head_submerged_seconds": 10,
    "distress_freq_hz": [1.0, 3.0],
    "static_bottom_seconds": 8,
}


def _kp(pts):
    arr = np.zeros((17, 3))
    for i, (x, y) in pts.items():
        arr[i] = (x, y, 0.9)
    return arr


def _make_track(history):
    tr = Track(track_id=1)
    for ts, bbox, kps in history:
        tr.update(ts, np.asarray(bbox, float), kps)
    return tr


def test_static_bottom_triggers_emergency():
    fe = FeatureExtractor(CFG, fps=15)
    bbox = [100, 470, 140, 500]  # bottom of 480-high frame
    history = []
    t0 = time.time()
    for i in range(15 * 10):  # 10s static
        history.append((t0 + i / 15, bbox, _kp({0: (120, 480)})))
    tr = _make_track(history)
    feats = fe.extract(tr, waterline_y=200, bottom_y=480)
    assert feats.f5_static_bottom == 1.0
    assert feats.stage == Stage.C_BOTTOM
    assert feats.risk >= 0.99


def test_normal_swimmer_low_risk():
    fe = FeatureExtractor(CFG, fps=15)
    history = []
    t0 = time.time()
    for i in range(15 * 5):
        x = 100 + i * 4  # moving horizontally
        history.append((
            t0 + i / 15,
            [x, 100, x + 40, 130],
            _kp({0: (x + 20, 95), 5: (x + 10, 110), 6: (x + 30, 110),
                 11: (x + 12, 125), 12: (x + 28, 125)}),
        ))
    tr = _make_track(history)
    feats = fe.extract(tr, waterline_y=200, bottom_y=480)
    assert feats.stage == Stage.NORMAL
    assert feats.risk < 0.55


def test_fusion_emergency_on_bottom():
    fe = FeatureExtractor(CFG, fps=15)
    bbox = [100, 470, 140, 500]
    t0 = time.time()
    history = [(t0 + i / 15, bbox, _kp({0: (120, 480)})) for i in range(150)]
    tr = _make_track(history)
    f = fe.extract(tr, waterline_y=200, bottom_y=480)
    fusion = FusionEngine(0.55, 0.80, 2)
    out = fusion.decide({"cam0": {1: f}})
    assert out[0].level == AlertLevel.EMERGENCY

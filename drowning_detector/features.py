"""Drowning behavior feature extraction.

Implements the three-stage drowning state machine:
  Stage A — Active Distress  (清醒掙扎期)
  Stage B — Unconscious Float (意識喪失期)
  Stage C — Static Bottom     (沉底期)

Plus generic per-track features F1..F5 used for the weighted risk score.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

from .detector import KP_INDEX
from .tracker import Track


class Stage(Enum):
    NORMAL = "normal"
    A_DISTRESS = "stage_a_distress"
    B_UNCONSCIOUS = "stage_b_unconscious"
    C_BOTTOM = "stage_c_bottom"


@dataclass
class Features:
    f1_immobility: float = 0.0
    f2_vertical: float = 0.0
    f3_head_submerged: float = 0.0
    f4_distress_motion: float = 0.0
    f5_static_bottom: float = 0.0
    stage: Stage = Stage.NORMAL
    risk: float = 0.0


def _kp(kps: np.ndarray, name: str) -> Optional[np.ndarray]:
    pt = kps[KP_INDEX[name]]
    return pt[:2] if pt[2] > 0.3 else None


def _bbox_center(b: np.ndarray) -> np.ndarray:
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


class FeatureExtractor:
    def __init__(self, cfg: dict, fps: int = 15):
        self.cfg = cfg
        self.fps = fps
        self.weights = np.array(cfg["weights"], dtype=float)
        self.immobility_T = cfg["immobility_seconds"]
        self.vert_angle = cfg["vertical_angle_deg"]
        self.head_T = cfg["head_submerged_seconds"]
        self.freq_lo, self.freq_hi = cfg["distress_freq_hz"]
        self.bottom_T = cfg["static_bottom_seconds"]

    # ------------------------------------------------------------------ utils
    def _displacement(self, track: Track, seconds: float) -> float:
        if len(track.history) < 2:
            return 0.0
        ts_now = track.history[-1][0]
        pts = [_bbox_center(b) for ts, b, _ in track.history if ts_now - ts <= seconds]
        if len(pts) < 2:
            return 0.0
        return float(np.linalg.norm(pts[-1] - pts[0]))

    def _vertical_angle(self, kps: np.ndarray) -> Optional[float]:
        ls, rs = _kp(kps, "l_shoulder"), _kp(kps, "r_shoulder")
        lh, rh = _kp(kps, "l_hip"), _kp(kps, "r_hip")
        if ls is None or rs is None or lh is None or rh is None:
            return None
        sh = (ls + rs) / 2
        hp = (lh + rh) / 2
        v = hp - sh
        return float(np.degrees(np.arctan2(abs(v[1]), abs(v[0]) + 1e-6)))

    def _wrist_freq(self, track: Track) -> float:
        ys = []
        for _, _, k in track.history:
            w = _kp(k, "r_wrist") or _kp(k, "l_wrist")
            if w is not None:
                ys.append(w[1])
        if len(ys) < self.fps * 2:
            return 0.0
        ys = np.array(ys) - np.mean(ys)
        spec = np.abs(np.fft.rfft(ys))
        freqs = np.fft.rfftfreq(len(ys), d=1.0 / self.fps)
        peak = freqs[int(np.argmax(spec))]
        return float(peak)

    # -------------------------------------------------------- stage detectors
    def _stage_a(self, f: Features, kps: np.ndarray) -> bool:
        a1 = f.f2_vertical >= 0.5
        a2 = f.f4_distress_motion >= 0.5
        nose, l_ear, r_ear = _kp(kps, "nose"), _kp(kps, "l_ear"), _kp(kps, "r_ear")
        a3 = False
        if nose is not None and l_ear is not None and r_ear is not None:
            ear_y = (l_ear[1] + r_ear[1]) / 2
            a3 = nose[1] < ear_y - 5  # head tilted back, nose above ears
        return a1 and (a2 or a3)

    def _stage_b(self, track: Track, kps: np.ndarray) -> bool:
        nose = _kp(kps, "nose")
        l_ear, r_ear = _kp(kps, "l_ear"), _kp(kps, "r_ear")
        ls, rs = _kp(kps, "l_shoulder"), _kp(kps, "r_shoulder")
        if ls is None or rs is None:
            return False
        # B1: face-down — nose missing or below ears + horizontal shoulders
        ear_y = ((l_ear[1] if l_ear is not None else 0)
                 + (r_ear[1] if r_ear is not None else 0)) / 2
        b1 = nose is None or (l_ear is not None and r_ear is not None and nose[1] > ear_y)
        b1 = b1 and abs(ls[1] - rs[1]) < 15

        # B2: brownian drift — slow speed, no net displacement
        net = self._displacement(track, 8.0)
        speed = net / 8.0
        b2 = speed < 5.0  # px/s

        # B3: limbs limp — wrists/ankles below hip, no FFT peak
        lh, rh = _kp(kps, "l_hip"), _kp(kps, "r_hip")
        b3 = False
        if lh is not None and rh is not None:
            hip_y = (lh[1] + rh[1]) / 2
            wrist = _kp(kps, "l_wrist") or _kp(kps, "r_wrist")
            ankle = _kp(kps, "l_ankle") or _kp(kps, "r_ankle")
            limp = (wrist is None or wrist[1] > hip_y) and (
                ankle is None or ankle[1] > hip_y
            )
            b3 = limp and self._wrist_freq(track) < self.freq_lo
        return bool(b1 and b2 and b3)

    # -------------------------------------------------------------- main API
    def extract(self, track: Track, waterline_y: int, bottom_y: int) -> Features:
        f = Features()
        if not track.history:
            return f
        ts_now, bbox, kps = track.history[-1]

        # F1 immobility
        disp = self._displacement(track, self.immobility_T)
        f.f1_immobility = float(np.clip(1.0 - disp / 30.0, 0.0, 1.0))

        # F2 vertical posture
        ang = self._vertical_angle(kps)
        if ang is not None:
            f.f2_vertical = 1.0 if ang > self.vert_angle else ang / 90.0

        # F3 head submerged
        nose = _kp(kps, "nose") or _kp(kps, "l_ear") or _kp(kps, "r_ear")
        if nose is not None and nose[1] > waterline_y:
            submerged_secs = sum(
                1 for ts, _, k in track.history
                if (_kp(k, "nose") is not None and _kp(k, "nose")[1] > waterline_y)
            ) / self.fps
            f.f3_head_submerged = float(np.clip(submerged_secs / self.head_T, 0.0, 1.0))

        # F4 distress motion
        peak = self._wrist_freq(track)
        in_band = self.freq_lo <= peak <= self.freq_hi
        horiz = self._displacement(track, 3.0)
        f.f4_distress_motion = 1.0 if (in_band and horiz < 10) else 0.0

        # F5 static bottom sinking
        center_y = _bbox_center(bbox)[1]
        on_bottom = center_y >= bottom_y - 10 or track.missed > self.fps * 2
        if on_bottom and self._displacement(track, self.bottom_T) < 8:
            f.f5_static_bottom = 1.0

        # ------------------------------------------------------------ stage
        if f.f5_static_bottom >= 1.0:
            f.stage = Stage.C_BOTTOM
            f.risk = 1.0
        elif self._stage_b(track, kps):
            f.stage = Stage.B_UNCONSCIOUS
            f.risk = 0.85
        elif self._stage_a(f, kps):
            f.stage = Stage.A_DISTRESS
            f.risk = float(
                self.weights @ np.array(
                    [f.f1_immobility, f.f2_vertical, f.f3_head_submerged, f.f4_distress_motion]
                )
            )
        else:
            f.stage = Stage.NORMAL
            f.risk = float(
                self.weights @ np.array(
                    [f.f1_immobility, f.f2_vertical, f.f3_head_submerged, f.f4_distress_motion]
                )
            )
        return f

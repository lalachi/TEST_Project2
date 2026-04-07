"""Multi-camera fusion + alert level decision."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List

from .features import Features, Stage


class AlertLevel(Enum):
    NONE = 0
    PREALARM = 1
    EMERGENCY = 2


@dataclass
class FusedDecision:
    track_id: int
    risk: float
    stage: Stage
    level: AlertLevel
    cam_ids: List[str]


class FusionEngine:
    def __init__(self, prealarm: float, emergency: float, multi_view_required: int):
        self.prealarm = prealarm
        self.emergency = emergency
        self.multi_view_required = multi_view_required

    def decide(self, per_cam: Dict[str, Dict[int, Features]]) -> List[FusedDecision]:
        # NOTE: cross-camera identity assumed pre-aligned via geometric calibration.
        # Here we group by track_id directly; production should use homography.
        grouped: Dict[int, List[tuple]] = {}
        for cam_id, tracks in per_cam.items():
            for tid, f in tracks.items():
                grouped.setdefault(tid, []).append((cam_id, f))

        out: List[FusedDecision] = []
        for tid, items in grouped.items():
            max_risk = max(f.risk for _, f in items)
            stage = max((f.stage for _, f in items), key=lambda s: list(Stage).index(s))
            n_emerg = sum(1 for _, f in items if f.risk >= self.emergency)

            if stage == Stage.C_BOTTOM:
                level = AlertLevel.EMERGENCY
            elif n_emerg >= self.multi_view_required or max_risk >= 0.95:
                level = AlertLevel.EMERGENCY
            elif max_risk >= self.prealarm:
                level = AlertLevel.PREALARM
            else:
                level = AlertLevel.NONE

            out.append(FusedDecision(
                track_id=tid, risk=max_risk, stage=stage,
                level=level, cam_ids=[c for c, _ in items],
            ))
        return out

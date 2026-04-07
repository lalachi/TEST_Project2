"""Alert dispatcher: GPIO lights + MQTT publish + backend push."""
from __future__ import annotations

import json
import logging
import time
from typing import Optional

from .fusion import AlertLevel, FusedDecision

log = logging.getLogger(__name__)


class AlertDispatcher:
    def __init__(self, gpio=None, mqtt=None, cam_id: str = "cam0"):
        self.gpio = gpio
        self.mqtt = mqtt
        self.cam_id = cam_id
        self._last_emergency_ts: float = 0.0

    def dispatch(self, decision: FusedDecision, snapshot: Optional[bytes] = None) -> None:
        payload = {
            "ts": time.time(),
            "cam_id": self.cam_id,
            "track_id": decision.track_id,
            "risk": decision.risk,
            "stage": decision.stage.value,
            "level": decision.level.name,
        }

        if decision.level == AlertLevel.PREALARM:
            if self.gpio:
                self.gpio.flash_yellow()
            if self.mqtt:
                self.mqtt.publish(f"pool/{self.cam_id}/prealarm", json.dumps(payload))
            log.warning("PRE-ALARM %s", payload)

        elif decision.level == AlertLevel.EMERGENCY:
            now = time.time()
            if now - self._last_emergency_ts < 5:
                return
            self._last_emergency_ts = now
            if self.gpio:
                self.gpio.flash_red()
                self.gpio.buzzer_on()
            if self.mqtt:
                self.mqtt.publish(f"pool/{self.cam_id}/alert", json.dumps(payload))
            log.error("EMERGENCY %s", payload)

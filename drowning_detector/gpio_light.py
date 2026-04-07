"""GPIO control for warning lights and buzzer (Jetson.GPIO / lgpio)."""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

try:
    import Jetson.GPIO as GPIO  # type: ignore
    _BACKEND = "jetson"
except ImportError:
    GPIO = None
    _BACKEND = "stub"


class GpioLight:
    def __init__(self, yellow_pin: int, red_pin: int, buzzer_pin: int):
        self.yellow_pin = yellow_pin
        self.red_pin = red_pin
        self.buzzer_pin = buzzer_pin
        if GPIO is not None:
            GPIO.setmode(GPIO.BCM)
            for p in (yellow_pin, red_pin, buzzer_pin):
                GPIO.setup(p, GPIO.OUT, initial=GPIO.LOW)
        else:
            log.warning("GPIO backend stubbed (no Jetson.GPIO).")

    def _set(self, pin: int, on: bool) -> None:
        if GPIO is not None:
            GPIO.output(pin, GPIO.HIGH if on else GPIO.LOW)
        else:
            log.info("[gpio-stub] pin %d -> %s", pin, on)

    def flash_yellow(self) -> None:
        self._set(self.yellow_pin, True)

    def flash_red(self) -> None:
        self._set(self.red_pin, True)

    def buzzer_on(self) -> None:
        self._set(self.buzzer_pin, True)

    def all_off(self) -> None:
        for p in (self.yellow_pin, self.red_pin, self.buzzer_pin):
            self._set(p, False)

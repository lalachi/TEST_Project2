"""Thin paho-mqtt wrapper."""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

try:
    import paho.mqtt.client as mqtt  # type: ignore
except ImportError:
    mqtt = None


class MqttClient:
    def __init__(self, broker: str, port: int = 1883, client_id: str = "drowning"):
        self.broker = broker
        self.port = port
        if mqtt is None:
            log.warning("paho-mqtt not installed; using stub client")
            self.client = None
            return
        self.client = mqtt.Client(client_id=client_id)
        self.client.connect(broker, port, 60)
        self.client.loop_start()

    def publish(self, topic: str, payload: str) -> None:
        if self.client is None:
            log.info("[mqtt-stub] %s %s", topic, payload)
            return
        self.client.publish(topic, payload, qos=1)

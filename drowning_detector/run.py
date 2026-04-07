"""Main entrypoint: capture → detect → track → features → fuse → alert."""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import yaml

from .alert import AlertDispatcher
from .capture import Capture
from .detector import PoseDetector
from .features import FeatureExtractor
from .fusion import FusionEngine
from .gpio_light import GpioLight
from .mqtt_client import MqttClient
from .tracker import IoUTracker
from .waterline import WaterlineDetector

log = logging.getLogger(__name__)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="drowning_detector/config.yaml")
    ap.add_argument("--source", help="override camera source (file/rtsp)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    cam = cfg["cameras"][0]
    if args.source:
        cam["source"] = args.source

    cap = Capture(cam["source"], *cam["infer_size"], cam["fps"])
    detector = PoseDetector(cfg["model"]["pose_engine"],
                            conf=cfg["model"]["conf_thres"],
                            iou=cfg["model"]["iou_thres"])
    tracker = IoUTracker()
    waterline = WaterlineDetector(initial_y=cam["infer_size"][1] // 2)
    feats = FeatureExtractor(cfg["features"], fps=cam["fps"])
    fusion = FusionEngine(cfg["alert"]["prealarm_threshold"],
                          cfg["alert"]["emergency_threshold"],
                          cfg["alert"]["multi_view_required"])
    gpio = GpioLight(**cfg["gpio"])
    mqttc = MqttClient(cfg["mqtt"]["broker"], cfg["mqtt"]["port"])
    dispatcher = AlertDispatcher(gpio=gpio, mqtt=mqttc, cam_id=cam["id"])

    bottom_y = cam["infer_size"][1] - 5
    while True:
        frame = cap.read()
        if frame is None:
            break
        ts = time.time()
        wl = waterline.update(frame)
        dets = detector.infer(frame)
        tracks = tracker.update(ts, dets)
        per_track = {tr.track_id: feats.extract(tr, wl, bottom_y) for tr in tracks}
        decisions = fusion.decide({cam["id"]: per_track})
        for d in decisions:
            if d.level.value > 0:
                dispatcher.dispatch(d)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()

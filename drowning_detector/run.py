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


def _draw_overlay(frame, wl, decisions, tracks_feats):
    """Draw waterline, bboxes, risk scores and stage labels on frame."""
    import cv2
    h, w = frame.shape[:2]

    # waterline
    cv2.line(frame, (0, wl), (w, wl), (255, 255, 0), 1)
    cv2.putText(frame, "waterline", (5, wl - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

    colors = {"NONE": (0, 200, 0), "PREALARM": (0, 255, 255), "EMERGENCY": (0, 0, 255)}
    for d in decisions:
        color = colors.get(d.level.name, (200, 200, 200))
        label = f"ID{d.track_id} {d.stage.value} risk={d.risk:.2f}"
        # find bbox from features source (approximation: use track_id)
        cv2.putText(frame, label, (10, 30 + d.track_id * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="drowning_detector/config.yaml")
    ap.add_argument("--source", help="override camera source (file/rtsp/webcam/0)")
    ap.add_argument("--webcam", nargs="?", const="0", default=None,
                    help="use webcam as input (default device 0, e.g. --webcam 2)")
    ap.add_argument("--show", action="store_true",
                    help="show live preview window with overlay (auto-on for webcam)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    cam = cfg["cameras"][0]

    # --webcam takes precedence over --source
    if args.webcam is not None:
        cam["source"] = args.webcam  # "0", "1", etc.
        args.show = True             # auto-enable preview for webcam
    elif args.source:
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

    show = args.show
    bottom_y = cam["infer_size"][1] - 5
    log.info("Source: %s | show=%s", cam["source"], show)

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

        if show:
            import cv2
            disp = _draw_overlay(frame.copy(), wl, decisions, per_track)
            cv2.imshow("Drowning Detector", disp)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:  # q or ESC
                break

    cap.release()
    if show:
        import cv2
        cv2.destroyAllWindows()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()

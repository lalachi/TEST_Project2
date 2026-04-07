"""Interactive water-line / pool ROI calibration tool.

Click two points to define the waterline; press 's' to save to config.yaml.
"""
from __future__ import annotations

import argparse
import sys

import cv2
import yaml

points = []


def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
        points.append((x, y))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--config", default="drowning_detector/config.yaml")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.source)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        print("Cannot read source", file=sys.stderr)
        return 1

    cv2.namedWindow("calibrate")
    cv2.setMouseCallback("calibrate", on_click)
    while True:
        disp = frame.copy()
        for p in points:
            cv2.circle(disp, p, 6, (0, 255, 0), -1)
        if len(points) == 2:
            cv2.line(disp, points[0], points[1], (0, 255, 255), 2)
        cv2.imshow("calibrate", disp)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("s") and len(points) == 2:
            cfg = yaml.safe_load(open(args.config))
            cfg["cameras"][0]["waterline_roi"] = [list(p) for p in points]
            yaml.safe_dump(cfg, open(args.config, "w"))
            print("Saved waterline:", points)
            return 0
        if key == 27:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())

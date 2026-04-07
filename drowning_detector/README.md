# Pool Drowning Detection

Edge-based drowning detection (Jetson / RPi5 + RGB 135° FOV 1080P cameras).

## Pipeline
`capture → YOLOv11-pose → ByteTrack → features (3-stage state machine) → fusion → alert (GPIO + MQTT + App)`

## Drowning Stages
- **Stage A — 清醒掙扎期** (10s~1min): vertical, arm flailing, head tilted back
- **Stage B — 意識喪失期** (≤30s): face-down, brownian drift, limp limbs
- **Stage C — 沉底期**: static on pool floor → hard emergency trigger

## Run
```bash
pip install ultralytics opencv-python paho-mqtt pyyaml numpy
python -m drowning_detector.run --source rtsp://... --config drowning_detector/config.yaml
pytest drowning_detector/tests
```

See `config.yaml` for thresholds, weights, GPIO pins, MQTT broker.

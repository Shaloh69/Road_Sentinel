#!/usr/bin/env python3
"""
Road Sentinel — server-side camera ingest supervisor (runs on irm-pc).

Starts one camera_sender.py --live-sync per camera and restarts it if it
exits. Each sender reads its camera's H.264 stream through that camera's Pi
relay (raspi_scripts/camera/camera_relay.py), analyses every frame on the
local AI service, draws each frame's own boxes into the live view, plays it
out smoothly by camera time, records, and forwards detections to Node — the
pipeline the Pis used to run, moved next to the GPU.

Why: on the Pis' hotspot uplinks the JPEG pipeline reached 1-2 fps; the
camera's own H.264 stream is 15 fps in ~38 KB/s (measured 2026-11-28).

Cameras come from cameras.env next to this file (gitignored, holds the camera
logins), one per line:

    CAM-A-001=rtsp://USER:PASS@<pi4-tailscale-ip>:8554/cam/realmonitor?channel=1&subtype=1
    CAM-B-002=rtsp://USER:PASS@<pi5-tailscale-ip>:8554/cam/realmonitor?channel=1&subtype=1
"""

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SENDER = REPO / "raspi_scripts" / "camera" / "camera_sender.py"
LOG_DIR = HERE / "logs"
STAGING = Path(r"E:\RoadSentinel\ingest-staging")
RESTART_WAIT = 5.0


def media_dir() -> str:
    """The AI service's MEDIA_DIR. The senders move finished recordings
    straight into it (RS_MEDIA_DIR, see camera_sender Recorder) rather than
    POSTing ~140 MB files to the AI, which stalled detection."""
    env = REPO / "server" / "ai-service" / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("MEDIA_DIR="):
                return line.split("=", 1)[1].strip().strip('"')
    return r"E:\RoadSentinel\media"


def load_cameras() -> dict:
    cams = {}
    for line in (HERE / "cameras.env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            cam_id, url = line.split("=", 1)
            cams[cam_id.strip()] = url.strip()
    return cams


def command(cam_id: str, url: str) -> list:
    return [
        sys.executable, "-u", str(SENDER),
        "--camera-id", cam_id,
        "--rtsp", url,
        "--ai", "http://127.0.0.1:8000",
        "--node", "http://127.0.0.1:3001",
        "--live-sync", "--no-discovery", "--no-adaptive-sampling",
        # Only labels recordings (the recorder paces by wall clock, so a wrong
        # value cannot speed clips up). The ANALYSED rate is whatever the
        # camera's substream sends: set it with raspi_scripts/camera/
        # set_camera_fps.py. 15 is these cameras' substream MAXIMUM (ONVIF
        # FrameRateRange 1-15, measured 2026-11-30), so 25 only padded the
        # recordings with duplicate frames.
        "--fps", "15",
        "--live-width", "0",      # full 640x480: no uplink to save any more
        "--quality", "70",
        "--ai-in-flight", "3",
        "--record", "--record-dir", str(STAGING),
    ]


def main() -> None:
    LOG_DIR.mkdir(exist_ok=True)
    STAGING.mkdir(parents=True, exist_ok=True)
    cams = load_cameras()
    procs: dict = {}
    print(f"ingest: {len(cams)} camera(s): {', '.join(cams)}", flush=True)
    while True:
        for cam_id, url in cams.items():
            p = procs.get(cam_id)
            if p is None or p.poll() is not None:
                if p is not None:
                    print(f"ingest: {cam_id} exited ({p.returncode}), restarting", flush=True)
                    time.sleep(RESTART_WAIT)
                log = open(LOG_DIR / f"{cam_id}.log", "ab")
                procs[cam_id] = subprocess.Popen(
                    command(cam_id, url), stdout=log, stderr=subprocess.STDOUT,
                    cwd=str(SENDER.parent),
                    env={**os.environ, "RS_MEDIA_DIR": media_dir()})
                print(f"ingest: started {cam_id} (pid {procs[cam_id].pid})", flush=True)
        time.sleep(2)


if __name__ == "__main__":
    main()

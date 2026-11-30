#!/usr/bin/env python3
"""
Road Sentinel — Camera Frame Sender
Captures RTSP stream, POSTs JPEG frames to the AI service,
then forwards detections and incidents to the Node service for DB storage.
Also pushes one JPEG/second to Node for the MJPEG web stream.

Works on both Raspberry Pi 4 and Pi 5 (pure OpenCV + aiohttp, no Pi-specific libs).

Usage:
    python3 camera_sender.py \
        --camera-id CAM-A-001 \
        --rtsp rtsp://192.168.8.104:554/cam/realmonitor?channel=1&subtype=1 \
        --ai  http://192.168.8.50:8000 \
        --node http://192.168.8.50:3001
"""

import argparse
import asyncio
import heapq
import json
import logging
import os
import shutil
import signal
import socket
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse, urlunparse

import aiohttp
import cv2
import socketio as sio_lib

try:
    from onvif import ONVIFCamera  # onvif-zeep — optional, only needed for --ir-auto
    _ONVIF_OK = True
except ImportError:
    _ONVIF_OK = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("cam_sender")

# ── Config ────────────────────────────────────────────────────────────────────
JPEG_QUALITY             = 50
LIVE_WIDTH               = 480   # live-view frame width; AI keeps full size (see encode_live)
TARGET_FPS               = 30
FRAME_INTERVAL           = 1.0 / TARGET_FPS
RECONNECT_WAIT           = 3.0
AI_TIMEOUT               = 4.0
NODE_TIMEOUT             = 5.0
DETECTION_WRITE_INTERVAL = 1.0   # write at most 1 detection per second to Node
# A vehicle that reached this speed before stopping did pass by, so it stays
# counted; only one that never moved gets the stationary marker.
STATIONARY_MOVED_KMH = 8.0
INCIDENT_DEDUP_WINDOW    = 30.0  # suppress repeat incident type within this window (s)
FRAME_PUSH_INTERVAL      = 1.0 / 30  # push MJPEG frame to Node at up to 30 FPS
PUSH_ACK_TIMEOUT         = 3.0       # max wait for Node's ack of one live frame
SIO_DEAD_AFTER           = 5         # consecutive ack timeouts = dead socket, reconnect
PUSH_IN_FLIGHT           = 2         # live frames awaiting ack at once (see frame_push_loop)
AI_IN_FLIGHT             = 2         # AI requests at once (see ai_task); ai_connector limit is 2
UPLOAD_ATTEMPTS          = 3         # recording upload tries before the segment is dropped
UPLOAD_RETRY_SECS        = 30.0

# Auto-discovery
DISCOVERY_AFTER_FAILURES = 3     # consecutive open failures before triggering discovery
ONVIF_MULTICAST          = "239.255.255.250"
ONVIF_PROBE_PORT         = 3702
ONVIF_TIMEOUT            = 3.0   # seconds to wait for WS-Discovery responses
# Per port-554 probe. Covers ARP resolution as well as the TCP handshake: the
# kernel sends 3 ARP requests 1 s apart (mcast_solicit=3, retrans_time_ms=1000
# on the Pis), so an on-link host can take up to ~3 s to resolve. The old
# 0.5 s gave up mid-ARP. On its own this did NOT fix the missed camera — the
# burst was the cause; see RTSP_PORT_SCAN_BATCH.
RTSP_PORT_SCAN_TIMEOUT   = 3.5
# Hosts probed at once. Measured against Camera B, cache flushed before each
# trial, 3 rounds (2026-11-03): 16 at once -> silent 3/3, 4 -> answered 3/3,
# 1 -> answered 3/3. Dead hosts cost ~3 s each batch, so a full /24 would take
# ~3 min — the scan therefore stops at the first batch that finds something.
RTSP_PORT_SCAN_BATCH     = 4
RTSP_CAP_TEST_TIMEOUT    = 6.0   # seconds to test an RTSP URL with cv2

INCIDENT_TITLES = {
    "speeding":        "Speeding Detected",
    "crash":           "Crash / Collision Detected",
    "wrong_way":       "Wrong-Way Vehicle Detected",
    "stopped_vehicle": "Stopped Vehicle Detected",
    "congestion":      "Traffic Congestion",
    "illegal_parking": "Illegal Parking",
}


# ── Adaptive detection sampling (Phase 2) ─────────────────────────────────────
# Throttles AI-service calls based on recent scene activity instead of a fixed
# rate, to cut AI-service/network load while the road is empty — the common
# case for most of the day at a low-traffic blind curve. Never affects the
# live-view frame push (that stays at full rate regardless — see ai_task/
# frame_push_loop in run()), and always samples every eligible frame while a
# vehicle has been seen recently, so speed-tracking continuity is unaffected.
class AdaptiveSampler:
    ACTIVE_WINDOW_SECS = 5.0     # sample every frame if a vehicle was seen this recently
    IDLE_TIERS = [               # (idle_secs_threshold, sample_every_n_frames)
        (30.0, 3),
        (120.0, 6),
        (float("inf"), 10),
    ]

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._last_vehicle_at = time.monotonic()
        self._frames_since_ai = 0

    def note_result(self, result: dict) -> None:
        if result.get("detections"):
            self._last_vehicle_at = time.monotonic()

    def should_sample(self) -> bool:
        """Call once per eligible (not-ai_busy) frame; returns whether this frame should go to AI."""
        self._frames_since_ai += 1
        if not self.enabled:
            return True

        idle = time.monotonic() - self._last_vehicle_at
        if idle < self.ACTIVE_WINDOW_SECS:
            sample_every_n = 1
        else:
            sample_every_n = next(n for threshold, n in self.IDLE_TIERS if idle < threshold)

        if self._frames_since_ai >= sample_every_n:
            self._frames_since_ai = 0
            return True
        return False

# WS-Discovery Probe XML
_ONVIF_PROBE = (
    b'<?xml version="1.0" encoding="utf-8"?>'
    b'<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"'
    b' xmlns:a="http://schemas.xmlsoap.org/ws/2004/08/addressing"'
    b' xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery"'
    b' xmlns:dn="http://www.onvif.org/ver10/network/wsdl">'
    b"<s:Header>"
    b"<a:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</a:Action>"
    b"<a:MessageID>uuid:roadsentinel-probe-0001</a:MessageID>"
    b"<a:ReplyTo><a:Address>"
    b"http://schemas.xmlsoap.org/ws/2004/08/addressing/role/anonymous"
    b"</a:Address></a:ReplyTo>"
    b"<a:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</a:To>"
    b"</s:Header>"
    b"<s:Body>"
    b"<d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe>"
    b"</s:Body>"
    b"</s:Envelope>"
)


# ── Stats ─────────────────────────────────────────────────────────────────────
class Stats:
    def __init__(self, camera_id: str):
        self.camera_id   = camera_id
        self.sent        = 0
        self.errors      = 0
        self.dropped     = 0
        self._fps_window = deque(maxlen=90)
        self._last_log   = time.monotonic()

    def record_send(self, ok: bool):
        if ok:
            self.sent += 1
            self._fps_window.append(time.monotonic())
        else:
            self.errors += 1

    def record_drop(self):
        self.dropped += 1

    def log_if_due(self):
        now = time.monotonic()
        if now - self._last_log < 10:
            return
        self._last_log = now
        window = list(self._fps_window)
        fps = (len(window) - 1) / (window[-1] - window[0]) if len(window) >= 2 else 0.0
        log.info("[%s] sent=%d  errors=%d  dropped=%d  fps=%.1f",
                 self.camera_id, self.sent, self.errors, self.dropped, fps)


# ── Camera config fetch ────────────────────────────────────────────────────────
async def fetch_camera_config(
    session: aiohttp.ClientSession, node_url: str, camera_id: str
) -> dict:
    """Fetch per-camera settings (pixels_per_meter, speed_limit, detection_confidence) from Node."""
    try:
        async with session.get(
            f"{node_url.rstrip('/')}/api/cameras/{camera_id}",
            timeout=aiohttp.ClientTimeout(total=5.0),
        ) as resp:
            j = await resp.json()
            return j.get("data", {})
    except Exception as exc:
        log.warning("[%s] Could not fetch camera config from Node: %s", camera_id, exc)
        return {}


# ── Node service forwarder ────────────────────────────────────────────────────
class NodeForwarder:
    """
    Receives AI detection results and forwards them to the Node service.
    - Detections: throttled to 1 write per second.
    - Incidents:  forwarded immediately with a 30s dedup window per incident type.
    - Frames:     pushes latest JPEG to Node for MJPEG web stream (1/second).
    """

    def __init__(
        self,
        node_url: str,
        camera_id: str,
        session: aiohttp.ClientSession,
        confidence_threshold: float = 0.6,
    ):
        self._base           = node_url.rstrip("/")
        self._camera_id      = camera_id
        self._session        = session
        self._conf_thresh    = confidence_threshold
        self._last_det       = 0.0
        self._last_frame     = 0.0
        self._inc_last: dict[str, float] = {}
        self._push_in_flight = 0
        self._ack_timeouts   = 0
        self._sio_resetting  = False
        # Per AI vehicle_id: when its first sighting was posted, the highest
        # speed it reached, and whether its stationary marker went out.
        self._posted: dict[str, float] = {}
        self._top_speed: dict[str, float] = {}
        self._marked: dict[str, float] = {}
        self._last_prune = time.monotonic()

        # Socket.IO client — persistent WebSocket for low-latency frame streaming
        self._sio = sio_lib.AsyncClient(
            reconnection=True,
            reconnection_attempts=0,
            reconnection_delay=1,
            reconnection_delay_max=5,
            logger=False,
            engineio_logger=False,
        )

    async def handle(self, result: dict) -> None:
        detections = result.get("detections", [])
        incidents  = result.get("incidents",  [])
        now        = time.monotonic()

        # Only confirmed, moving vehicles are traffic (see is_traffic): no
        # row, no box, no sign for a parked car or a phantom. Node counts
        # DISTINCT vehicle_ids, so each vehicle is posted the moment it is
        # confirmed — by then it has a speed — outside the 1/s throttle: with
        # two cars in view, the throttle alone would never post the second.
        moving = [d for d in detections if is_traffic(d)]
        just_posted: set = set()
        for d in moving:
            vid = d.get("vehicle_id")
            if not vid:
                continue
            if d.get("speed") is not None:
                self._top_speed[vid] = max(self._top_speed.get(vid, 0.0), float(d["speed"]))
            if vid not in self._posted:
                self._posted[vid] = now
                just_posted.add(vid)
                await self._post_detection(d)
        # A vehicle confirmed while creeping (median speed between the AI's
        # stationary and moving thresholds) can then be found parked. One
        # marker row with stationary=1 tells Node to drop it from counts and
        # signs. Not for a car that drove in and then stopped: it did pass by.
        for d in detections:
            vid = d.get("vehicle_id")
            if (d.get("stationary") and vid and vid in self._posted
                    and vid not in self._marked
                    and self._top_speed.get(vid, 0.0) < STATIONARY_MOVED_KMH):
                self._marked[vid] = now
                await self._post_detection(d)

        # Throttled detection write — one per second, highest confidence first
        if moving and (now - self._last_det) >= DETECTION_WRITE_INTERVAL:
            self._last_det = now
            # Only one detection per interval reaches Node, and Node ignores
            # vehicles marked "leaving" when deciding VEHICLE INCOMING. So a
            # leaving car must never take the slot from one that is not
            # leaving, or an approaching car in the same frame would vanish.
            pool = [d for d in moving if d.get("direction") != "leaving"] or moving
            best = max(pool, key=lambda d: d.get("confidence", 0))
            if best.get("vehicle_id") not in just_posted:
                await self._post_detection(best)

        if now - self._last_prune > 300:
            self._last_prune = now
            for book in (self._posted, self._marked):
                for vid in [v for v, t in book.items() if now - t > 600]:
                    del book[vid]
            self._top_speed = {v: sp for v, sp in self._top_speed.items()
                               if v in self._posted or v in self._marked}

        # Incident forwarding — filter by confidence, deduplicated per type
        for inc in incidents:
            inc_type = str(inc.get("type", "other"))
            conf     = float(inc.get("confidence", 1.0))
            if conf < self._conf_thresh:
                log.debug("[%s] Skipping %s (conf %.2f < threshold %.2f)",
                          self._camera_id, inc_type, conf, self._conf_thresh)
                continue
            if (now - self._inc_last.get(inc_type, 0.0)) >= INCIDENT_DEDUP_WINDOW:
                self._inc_last[inc_type] = now
                await self._post_incident(inc)

    async def connect_socketio(self) -> None:
        """Connect persistent Socket.IO WebSocket for zero-RTT frame streaming."""
        try:
            await self._sio.connect(
                self._base,
                transports=["websocket"],
                wait_timeout=8,
            )
            log.info("[%s] Socket.IO stream connected → %s", self._camera_id, self._base)
        except Exception as exc:
            log.warning("[%s] Socket.IO connect failed (%s) — HTTP fallback active",
                        self._camera_id, exc)

    async def _reset_socketio(self) -> None:
        """Drop a wedged Socket.IO connection and dial a fresh one; frames go
        over HTTP meanwhile (push_raw checks _sio_resetting)."""
        self._sio_resetting = True
        log.warning("[%s] %d live-frame acks timed out in a row — reconnecting Socket.IO",
                    self._camera_id, self._ack_timeouts)
        try:
            try:
                # disconnect() can itself block on the dead socket's writes.
                await asyncio.wait_for(self._sio.disconnect(), timeout=5)
            except Exception:
                pass
            await self.connect_socketio()
        finally:
            self._ack_timeouts = 0
            self._sio_resetting = False

    async def disconnect_socketio(self) -> None:
        try:
            if self._sio.connected:
                await self._sio.disconnect()
        except Exception:
            pass

    async def _push_raw(self, jpeg_bytes: bytes) -> None:
        """Push frame via Socket.IO (zero RTT) or HTTP PUT fallback."""
        if self._sio.connected and not self._sio_resetting:
            # call(), not emit(): wait for Node's ack before the next frame.
            # emit() returns as soon as the bytes are buffered, so on a slow
            # uplink (4G measured at 64-95 KB/s on 2026-10-27, i.e. ~3-4
            # frames/s) the push loop kept offering ~30 fps, the modem queued
            # it, and frames arrived in bursts of 12 then stalls of 7+ s.
            # Waiting for the ack sends exactly as fast as the link delivers;
            # frame_q (maxsize 1) meanwhile keeps only the newest frame.
            try:
                await self._sio.call("pi_frame", {
                    "camera_id": self._camera_id,
                    "data":      jpeg_bytes,
                }, timeout=PUSH_ACK_TIMEOUT)
                self._ack_timeouts = 0
                return
            except sio_lib.exceptions.TimeoutError:
                # One timeout is a stalled link: drop the frame, the next is
                # newer. A run of them is a DEAD connection the client still
                # calls connected: seen on Pi 4 over a relayed Tailscale path
                # 2026-11-28, TCP at retransmit backoff 9 with 317 bytes ever
                # acked, live view black for minutes while new HTTP
                # connections to the same host worked. Rebuild it.
                self._ack_timeouts += 1
                if self._ack_timeouts >= SIO_DEAD_AFTER and not self._sio_resetting:
                    asyncio.create_task(self._reset_socketio())
                return
            except Exception:
                pass  # fall through to HTTP

        # HTTP fallback — fire-and-forget, max 2 in-flight
        if self._push_in_flight >= 2:
            return
        asyncio.create_task(self._push_http(jpeg_bytes))

    async def _push_http(self, jpeg_bytes: bytes) -> None:
        self._push_in_flight += 1
        try:
            async with self._session.put(
                f"{self._base}/api/cameras/{self._camera_id}/frame",
                data=jpeg_bytes,
                headers={"Content-Type": "image/jpeg", "Cache-Control": "no-store"},
                timeout=aiohttp.ClientTimeout(total=2.0),
            ) as resp:
                pass
        except Exception:
            pass
        finally:
            self._push_in_flight -= 1

    async def _post_detection(self, det: dict) -> None:
        bbox = det.get("bbox", {})
        body = {
            "camera_id":    self._camera_id,
            "vehicle_type": det.get("class", "unknown"),
            "speed":        det.get("speed"),
            "confidence":   det.get("confidence", 0),
            "bbox_x":       int(bbox.get("x", 0)),
            "bbox_y":       int(bbox.get("y", 0)),
            "bbox_width":   int(bbox.get("width", 0)),
            "bbox_height":  int(bbox.get("height", 0)),
            # "approaching" / "leaving" from the AI tracker; None until known.
            "direction":    det.get("direction"),
            # AI tracker id (one per passing vehicle) and parked flag.
            "vehicle_id":   det.get("vehicle_id"),
            "stationary":   bool(det.get("stationary")),
        }
        try:
            async with self._session.post(
                f"{self._base}/api/detections",
                json=body,
                timeout=aiohttp.ClientTimeout(total=NODE_TIMEOUT),
            ) as resp:
                if resp.status not in (200, 201):
                    log.debug("[%s] Detection POST %d", self._camera_id, resp.status)
        except Exception as exc:
            log.debug("[%s] Detection forward error: %s", self._camera_id, exc)

    async def _post_incident(self, inc: dict) -> None:
        inc_type = str(inc.get("type", "other"))
        title    = INCIDENT_TITLES.get(inc_type, inc_type.replace("_", " ").title())
        body = {
            "camera_id":     self._camera_id,
            "incident_type": inc_type,
            "severity":      inc.get("severity", "medium"),
            "title":         title,
            "description":   inc.get("description", ""),
            "confidence":    inc.get("confidence"),
            "status":        "active",
            # is_heuristic: True means the incident model isn't trained yet and
            # this came from IncidentDetector's brightness-variance placeholder,
            # not a real detection — surfaced so the client can label it as such.
            "metadata":      {"is_heuristic": bool(inc.get("is_heuristic", False))},
        }
        try:
            async with self._session.post(
                f"{self._base}/api/incidents",
                json=body,
                timeout=aiohttp.ClientTimeout(total=NODE_TIMEOUT),
            ) as resp:
                if resp.status in (200, 201):
                    log.warning("[%s] INCIDENT → Node: %s (%s)",
                                self._camera_id, inc_type, inc.get("severity"))
                else:
                    log.debug("[%s] Incident POST %d", self._camera_id, resp.status)
        except Exception as exc:
            log.debug("[%s] Incident forward error: %s", self._camera_id, exc)


# ── Recording (Phase 2 — opt-in via --record) ─────────────────────────────────
# Segments the RTSP stream into fixed-length local video files, uploads each
# finished segment to the AI service's local media storage, and registers it
# with Node's `recordings` table. Rotation/upload/POST all happen off the
# capture loop (fire-and-forget tasks, same pattern as ai_task/frame push)
# so recording never throttles the live capture rate. No-op when disabled.

def draw_boxes(frame, boxes):
    """Return a COPY of frame with boxes drawn. boxes: (bbox, label, conf,
    speed) tuples. Never draw on `frame` itself: the same array goes to the AI
    and the recorder, which would then see our own rectangles."""
    if not boxes:
        return frame
    out = frame.copy()
    for bbox, label, conf, speed in boxes:
        x, y = int(bbox.get("x", 0)), int(bbox.get("y", 0))
        w, h = int(bbox.get("width", 0)), int(bbox.get("height", 0))
        if w <= 0 or h <= 0:
            continue
        text = f"{label} {conf * 100:.0f}%" + (f" {speed:.0f} km/h" if speed else "")
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 255), 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(th + 4, y)
        cv2.rectangle(out, (x, ty - th - 4), (x + tw + 4, ty), (0, 200, 255), -1)
        cv2.putText(out, text, (x + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return out


def is_traffic(d: dict) -> bool:
    """A confirmed, moving vehicle: the only kind that is counted, drawn or
    posted. The AI confirms a track once it has a speed and has really
    travelled (TrafficDetector.CONFIRM_FRAMES); a phantom box on roadside
    furniture never does, and a parked car is flagged stationary. An AI
    service too old to send 'confirmed' is trusted as before."""
    return d.get("confirmed", True) and not d.get("stationary")


def boxes_of(result: dict) -> list:
    """Drawable boxes from an AI result: traffic only (see is_traffic)."""
    return [
        (d.get("bbox") or {}, d.get("class", "vehicle"), d.get("confidence", 0), d.get("speed"))
        for d in result.get("detections") or [] if is_traffic(d)
    ]


class Playout:
    """Smooth live view for --live-sync (server-side ingest).

    Frames reach the server in bursts: measured through the Pi relay and a
    DERP-relayed hotspot (2026-11-28), arrival wandered up to ~1 s from the
    camera's own frame clock, with gaps from 48 ms (median) to 700 ms. Pushing
    frames as they arrive shows that jitter as stutter. Each frame is instead
    released at its CAMERA time (stream PTS) plus a delay sized to the recent
    lateness (95th percentile + 50 ms, capped at MAX_DELAY), so playback runs
    at the camera's even 15 fps a fraction of a second behind real time.
    """
    MIN_DELAY = 0.15
    MAX_DELAY = 1.0     # the agreed ceiling for live-view lag
    WINDOW    = 20.0    # seconds of history for the clock anchor and lateness

    def __init__(self):
        self._heap: list = []
        self._seq = 0
        self._hist: deque = deque()      # (arrival, arrival - pts)
        self._anchor = None              # min(arrival - pts): the zero-delay clock
        self.delay = self.MIN_DELAY
        self._last_pushed = -1.0
        self._event = asyncio.Event()
        self.camera_id = ""
        self._shown = self._late = self._stale = 0
        self._stat_at = time.monotonic()

    def reset(self) -> None:
        """New stream (reconnect): its PTS restart, so the history is useless."""
        self._hist.clear()
        self._heap.clear()
        self._anchor = None
        self._last_pushed = -1.0

    def note(self, pts: float, arrival: float) -> None:
        """Record a frame's arrival (every frame, in read order)."""
        self._hist.append((arrival, arrival - pts))
        while self._hist and arrival - self._hist[0][0] > self.WINDOW:
            self._hist.popleft()
        offs = [o for _, o in self._hist]
        self._anchor = min(offs)
        late = sorted(o - self._anchor for o in offs)
        p95 = late[int(len(late) * 0.95)] if len(late) > 1 else 0.0
        self.delay = min(self.MAX_DELAY, max(self.MIN_DELAY, p95 + 0.05))

    def add(self, pts: float, jpeg: bytes) -> None:
        if self._anchor is None:
            return
        due = min(self._anchor + pts + self.delay, time.time() + self.MAX_DELAY)
        if due < time.time():
            self._late += 1   # arrived (or was analysed) after its slot
        self._seq += 1
        heapq.heappush(self._heap, (due, self._seq, pts, jpeg))
        self._event.set()

    async def run(self, push, shutdown: asyncio.Event) -> None:
        """Release frames on time, in camera order, via `push(jpeg)`."""
        while not shutdown.is_set():
            if not self._heap:
                self._event.clear()
                try:
                    await asyncio.wait_for(self._event.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    pass
                continue
            wait = self._heap[0][0] - time.time()
            if wait > 0:
                self._event.clear()
                try:
                    # Wakes early if a frame due sooner is added meanwhile.
                    await asyncio.wait_for(self._event.wait(), timeout=wait)
                except asyncio.TimeoutError:
                    pass
                continue
            _, _, pts, jpeg = heapq.heappop(self._heap)
            if pts <= self._last_pushed:
                self._stale += 1
                continue  # older than a frame already shown (AI finished it late)
            self._last_pushed = pts
            self._shown += 1
            now_m = time.monotonic()
            if now_m - self._stat_at >= 10:
                log.info("[%s] live: %.1f fps shown, delay %.2fs, late %d, stale %d",
                         self.camera_id, self._shown / (now_m - self._stat_at),
                         self.delay, self._late, self._stale)
                self._shown = self._late = self._stale = 0
                self._stat_at = now_m
            try:
                await push(jpeg)
            except Exception as exc:
                log.debug("live push error: %s", exc)


class Recorder:
    def __init__(
        self,
        camera_id: str,
        ai_url: str,
        node_url: Optional[str],
        ai_session: aiohttp.ClientSession,
        node_session: Optional[aiohttp.ClientSession],
        record_dir: str,
        segment_secs: float,
        fps: int,
        one_shot: bool = False,
    ):
        self._camera_id    = camera_id
        self._ai_url       = ai_url.rstrip("/")
        self._node_url     = node_url.rstrip("/") if node_url else None
        self._ai_session   = ai_session
        self._node_session = node_session
        self._segment_secs = segment_secs
        self._fps          = fps
        self._dir           = Path(record_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

        # One-shot mode backs the admin "clip the next N minutes" button: record
        # exactly ONE segment of segment_secs, then stop for good rather than
        # rolling into the next segment the way continuous --record does.
        self._one_shot     = one_shot
        self._done         = False

        self._writer: Optional[cv2.VideoWriter] = None
        self._path: Optional[Path] = None
        self._start_time: Optional[datetime] = None
        self._frame_size: Optional[tuple] = None
        self._frames_written = 0
        self._codec = ""
        self._boxes: list = []
        self._boxes_at = 0.0
        self._vehicle_count = 0
        self._incident_count = 0
        self._frames_with_vehicle: set = set()  # dedupe within a segment, approx

    @property
    def done(self) -> bool:
        """One-shot clip has finished its single segment (no-op from here)."""
        return self._done

    @property
    def active(self) -> bool:
        """A segment is currently being written."""
        return self._writer is not None

    def note_result(self, result: dict) -> None:
        """Called from ai_task with each AI response — accumulates counts for the segment."""
        # Keep the latest boxes so add_frame can burn them into the recording;
        # History then shows what was detected, not just bare footage.
        self._boxes = [
            (d.get("bbox") or {}, d.get("class", "vehicle"), d.get("confidence", 0), d.get("speed"))
            for d in result.get("detections") or []
        ]
        self._boxes_at = time.monotonic()
        if result.get("detections"):
            self._vehicle_count += 1  # frames-with-a-vehicle, not unique vehicles (no cross-frame ID here)
        if result.get("incidents"):
            self._incident_count += len(result["incidents"])

    def add_frame(self, frame) -> None:
        if self._done:
            return
        if self._writer is None:
            self._start_segment(frame)
        if self._writer is not None and self._start_time is not None:
            # Pace by wall clock, not by frames received. The file is stamped
            # at self._fps, but the camera delivered ~16 fps (325 frames in
            # 20 s, measured 2026-10-27), so writing each frame once made
            # clips play back at roughly double speed. Repeating or skipping
            # frames to match elapsed time keeps playback at real speed.
            elapsed = (datetime.now(timezone.utc) - self._start_time).total_seconds()
            due = int(elapsed * self._fps) + 1
            if self._frames_written < due:
                frame = self._draw_boxes(frame)
            try:
                while self._frames_written < due:
                    self._writer.write(frame)
                    self._frames_written += 1
            except Exception as exc:
                log.warning("[%s] Recording write failed: %s", self._camera_id, exc)

    BOX_HOLD_SECS = 1.5  # results arrive ~1/s on 4G; hold boxes until the next

    def _draw_boxes(self, frame):
        """Return a COPY with the latest detections drawn (see draw_boxes)."""
        if not self._boxes or time.monotonic() - self._boxes_at > self.BOX_HOLD_SECS:
            return frame
        return draw_boxes(frame, self._boxes)

    def _start_segment(self, frame) -> None:
        h, w = frame.shape[:2]
        self._frame_size = (w, h)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self._path = self._dir / f"{self._camera_id}_{ts}.mp4"
        # H.264 first: browsers cannot play mp4v (MPEG-4 Part 2) in <video>, so
        # History showed a dead player, and it was ~3.5x larger (20 s measured
        # at 4.40 MB mp4v vs ~1.2 MB avc1 on Pi 5). mp4v stays as a fallback
        # for an OpenCV build without an H.264 encoder.
        self._writer = None
        for codec in ("avc1", "mp4v"):
            writer = cv2.VideoWriter(str(self._path), cv2.VideoWriter_fourcc(*codec),
                                     self._fps, (w, h))
            if writer.isOpened():
                self._writer = writer
                break
            writer.release()
        if self._writer is None:
            log.warning("[%s] No video codec available — recording skipped", self._camera_id)
            return
        self._codec = codec
        self._frames_written = 0
        self._start_time = datetime.now(timezone.utc)
        self._vehicle_count = 0
        self._incident_count = 0
        log.info("[%s] Recording segment started: %s (%s)", self._camera_id,
                 self._path.name, self._codec)

    async def maybe_rotate(self) -> None:
        if self._writer is None or self._start_time is None:
            return
        elapsed = (datetime.now(timezone.utc) - self._start_time).total_seconds()
        if elapsed >= self._segment_secs:
            await self._finish_segment()

    async def close(self) -> None:
        if self._writer is not None:
            # Shutting down: close the file NOW, or the background task may
            # never run and the segment is left without its index.
            await self._finish_segment(release_now=True)

    async def _finish_segment(self, release_now: bool = False) -> None:
        writer, path, start_time = self._writer, self._path, self._start_time
        vehicle_count, incident_count = self._vehicle_count, self._incident_count
        w, h = self._frame_size or (0, 0)
        self._writer = None
        self._path = None
        self._start_time = None

        # A one-shot clip is finished the moment its single segment closes —
        # set this before the await below so a late add_frame cannot reopen it.
        if self._one_shot:
            self._done = True

        if writer is None or path is None or start_time is None:
            return
        if release_now:
            writer.release()
            writer = None
        end_time = datetime.now(timezone.utc)
        duration = (end_time - start_time).total_seconds()

        # Closing the file, upload and register all happen in a background
        # task — never in the caller, which is the frame loop. release() was
        # called here directly and blocked that loop for 17-26 s at every
        # rollover on irm-pc (2026-11-30: Camera A 12:26:58-12:27:15, Camera B
        # 11:41:36-11:41:55), freezing the live view and detection for both
        # the stream and the signs every 5 minutes.
        asyncio.create_task(self._upload_and_register(
            path, start_time, end_time, duration, w, h, vehicle_count, incident_count,
            writer=writer,
        ))

    async def _upload_and_register(
        self, path: Path, start_time: datetime, end_time: datetime,
        duration: float, w: int, h: int, vehicle_count: int, incident_count: int,
        writer: Optional[cv2.VideoWriter] = None,
    ) -> None:
        if writer is not None:
            # Off the event loop: finishing the file can take many seconds.
            await asyncio.to_thread(writer.release)
        recording_id = str(uuid.uuid4())
        try:
            file_size_mb = path.stat().st_size / (1024 * 1024)
        except OSError:
            file_size_mb = None

        # Retried, because a failed upload loses the segment (the file is
        # deleted below). Every segment from 20:46-21:05 on 2026-11-03 failed
        # on its single attempt with HTTP 400 and was gone. The server's reply
        # is logged too: the status alone could not say why.
        video_url = None
        rel = f"recordings/{self._camera_id}/{recording_id}.mp4"
        # On the server itself (the irm-pc ingest sets RS_MEDIA_DIR to the AI's
        # MEDIA_DIR) the segment is MOVED into place instead of POSTed. The AI's
        # upload endpoint reads the whole ~140 MB body and writes it on its
        # single event loop; with both cameras rolling over together that
        # stalled every detection for ~2 min after each rollover
        # (2026-11-30, 12:34:53-12:36:43 and 12:40:04-12:41:55).
        media_dir = os.getenv("RS_MEDIA_DIR")
        if media_dir:
            try:
                dest = Path(media_dir) / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                await asyncio.to_thread(shutil.move, str(path), str(dest))
                video_url = f"/media/{rel}"   # what the AI's upload would return
            except Exception as exc:
                log.warning("[%s] Recording move to %s failed: %s",
                            self._camera_id, media_dir, exc)
        for attempt in range(1, UPLOAD_ATTEMPTS + 1):
            if media_dir:
                break
            try:
                with open(path, "rb") as f:
                    data = aiohttp.FormData()
                    data.add_field("file", f, filename=path.name, content_type="video/mp4")
                    data.add_field("path", rel)
                    async with self._ai_session.post(
                        f"{self._ai_url}/api/storage/upload",
                        data=data,
                        # Sized to the file: a flat 60 s failed any segment over
                        # ~5 MB on the 4G uplink (64-95 KB/s measured).
                        # Assumes >= 20 KB/s.
                        timeout=aiohttp.ClientTimeout(
                            total=max(60.0, (file_size_mb or 0) * 1024 * 1024 / 20_000)),
                    ) as resp:
                        if resp.status == 200:
                            payload = await resp.json()
                            video_url = payload.get("url")
                            break
                        body = (await resp.text())[:200]
                        log.warning("[%s] Recording upload failed (status %d, attempt %d/%d): %s",
                                    self._camera_id, resp.status, attempt, UPLOAD_ATTEMPTS, body)
            except Exception as exc:
                log.warning("[%s] Recording upload error (attempt %d/%d): %s",
                            self._camera_id, attempt, UPLOAD_ATTEMPTS, exc)
            if attempt < UPLOAD_ATTEMPTS:
                await asyncio.sleep(UPLOAD_RETRY_SECS)

        if self._node_url and self._node_session:
            try:
                body = {
                    "id": recording_id,
                    "camera_id": self._camera_id,
                    "start_time": start_time.isoformat(),
                    "end_time": end_time.isoformat(),
                    "duration_seconds": round(duration),
                    "video_url": video_url,
                    "file_size_mb": round(file_size_mb, 2) if file_size_mb else None,
                    "format": "mp4",
                    "resolution": f"{w}x{h}" if w and h else None,
                    "fps": self._fps,
                    "status": "completed" if video_url else "failed",
                    "vehicle_count": vehicle_count,
                    "incident_count": incident_count,
                }
                async with self._node_session.post(
                    f"{self._node_url}/api/recordings",
                    json=body,
                    timeout=aiohttp.ClientTimeout(total=NODE_TIMEOUT),
                ) as resp:
                    if resp.status not in (200, 201):
                        log.warning("[%s] Recording metadata POST failed (status %d)",
                                    self._camera_id, resp.status)
                    else:
                        log.info("[%s] Recording registered: %s (%.0fs, %d vehicle frames, %d incidents)",
                                  self._camera_id, path.name, duration, vehicle_count, incident_count)
            except Exception as exc:
                log.warning("[%s] Recording metadata POST error: %s", self._camera_id, exc)

        # Local file is only a staging area — remove it once uploaded (or if
        # upload failed, still remove it rather than filling up the Pi's SD card;
        # the segment is lost in that case, same as a dropped detection would be).
        try:
            path.unlink(missing_ok=True)
        except Exception:
            pass


# ── On-demand clips (admin "clip the next 15/30 min" button) ──────────────────
# The admin presses a button in the dashboard; Node holds the request; this
# claims it and records exactly that long into ONE segment, reusing the same
# upload-and-register path as continuous recording so the clip shows up in
# History like any other. Works whether or not --record is on: this is the
# operator's manual "capture some footage for the dataset right now" path.

CLIP_POLL_INTERVAL = 5.0  # seconds between checks for a pending clip request


class ClipController:
    def __init__(
        self,
        camera_id: str,
        ai_url: str,
        node_url: str,
        ai_session: aiohttp.ClientSession,
        node_session: aiohttp.ClientSession,
        record_dir: str,
        fps: int,
    ):
        self._camera_id    = camera_id
        self._ai_url       = ai_url
        self._node_url     = node_url.rstrip("/")
        self._ai_session   = ai_session
        self._node_session = node_session
        self._record_dir   = record_dir
        self._fps          = fps
        self._clip: Optional[Recorder] = None

    @property
    def active(self) -> bool:
        return self._clip is not None and not self._clip.done

    def add_frame(self, frame) -> None:
        if self.active:
            self._clip.add_frame(frame)   # type: ignore[union-attr]

    def note_result(self, result: dict) -> None:
        if self.active:
            self._clip.note_result(result)  # type: ignore[union-attr]

    async def maybe_finish(self) -> None:
        if self._clip is not None:
            await self._clip.maybe_rotate()
            if self._clip.done:
                self._clip = None

    async def poll(self) -> None:
        """Claim a pending clip request from Node and begin recording it.

        Claim-on-read on the server side: the GET both returns and clears the
        request, so one press records one clip. Skipped while a clip is already
        running — the request stays queued (or lapses) rather than interrupting
        the one in progress.
        """
        if self.active:
            return
        try:
            async with self._node_session.get(
                f"{self._node_url}/api/recordings/pending/{self._camera_id}",
                timeout=aiohttp.ClientTimeout(total=NODE_TIMEOUT),
            ) as resp:
                if resp.status != 200:
                    return
                data = (await resp.json()).get("data") or {}
        except Exception as exc:
            log.debug("[%s] Clip poll error: %s", self._camera_id, exc)
            return

        pending = data.get("pending")
        if not pending:
            return

        try:
            minutes = int(pending.get("minutes", 15))
        except (TypeError, ValueError):
            minutes = 15
        secs = max(1, minutes) * 60

        self._clip = Recorder(
            camera_id=self._camera_id,
            ai_url=self._ai_url,
            node_url=self._node_url,
            ai_session=self._ai_session,
            node_session=self._node_session,
            record_dir=self._record_dir,
            segment_secs=secs,
            fps=self._fps,
            one_shot=True,
        )
        log.info("[%s] 🎬 Clip requested by admin — recording %d min (%s)",
                 self._camera_id, minutes, pending.get("id", "?"))

    async def close(self) -> None:
        if self._clip is not None:
            await self._clip.close()
            self._clip = None


# ── Camera IP Auto-Discovery ──────────────────────────────────────────────────

def _get_local_subnet() -> str:
    """Best-guess local /24 subnet, e.g. '192.168.8'."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ".".join(ip.split(".")[:3])
    except Exception:
        return "192.168.1"


def _onvif_discover(timeout: float = ONVIF_TIMEOUT) -> list:
    """
    Send ONVIF WS-Discovery Probe via UDP multicast.
    Returns list of IP addresses that responded.
    """
    discovered: list = []
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 4)
        sock.settimeout(timeout)
        sock.sendto(_ONVIF_PROBE, (ONVIF_MULTICAST, ONVIF_PROBE_PORT))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                _, addr = sock.recvfrom(65536)
                ip = addr[0]
                if ip not in discovered:
                    discovered.append(ip)
                    log.debug("ONVIF: discovered device at %s", ip)
            except socket.timeout:
                break
            except OSError:
                break
    except Exception as exc:
        log.debug("ONVIF probe error: %s", exc)
    finally:
        try:
            sock.close()
        except Exception:
            pass
    return discovered


def _port_open(host: str, port: int, timeout: float = RTSP_PORT_SCAN_TIMEOUT) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


# ip -> monotonic time it failed this camera's RTSP login. Expires so an
# address DHCP later hands to the right camera is not skipped forever.
_REJECTED_RTSP: dict = {}
REJECTED_RTSP_TTL = 600  # s


def _scan_subnet_for_rtsp(subnet: str, exclude: set) -> list:
    """Threaded scan of subnet/24 for hosts with port 554 open."""
    found: list = []
    lock = threading.Lock()

    def probe(i: int):
        ip = f"{subnet}.{i}"
        if ip in exclude:
            return
        if _port_open(ip, 554):
            with lock:
                found.append(ip)
                log.debug("Port scan: port 554 open at %s", ip)

    # In small batches, not all 254 at once. Camera B does not answer ARP that
    # arrives in a burst: it sat at .103 with RTSP open while every parallel
    # sweep found nothing, and a packet trace showed it ignore three ARP
    # requests from the scan, then answer the identical request from a lone
    # probe within 10 ms. Neither a longer timeout nor batches of 16 helped
    # (both tested); see RTSP_PORT_SCAN_BATCH for the measurement.
    # Start at .100: the routers' DHCP has given these cameras .101-.127, so
    # the likely hosts come first, and stop at the first batch with a hit.
    order = list(range(100, 255)) + list(range(1, 100))
    for start in range(0, len(order), RTSP_PORT_SCAN_BATCH):
        threads = [threading.Thread(target=probe, args=(i,), daemon=True)
                   for i in order[start:start + RTSP_PORT_SCAN_BATCH]]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=RTSP_PORT_SCAN_TIMEOUT + 0.5)
        if found:
            break
    return found


def _test_rtsp_url(rtsp_url: str, timeout: float = RTSP_CAP_TEST_TIMEOUT) -> bool:
    """Return True if cv2 can open and read a frame from rtsp_url within timeout."""
    result = [False]

    def _try():
        try:
            cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ret, _ = cap.read()
            cap.release()
            result[0] = bool(ret)
        except Exception:
            result[0] = False

    t = threading.Thread(target=_try, daemon=True)
    t.start()
    t.join(timeout=timeout)
    return result[0]


def _replace_rtsp_host(rtsp_url: str, new_host: str) -> str:
    """Swap the hostname in an RTSP URL, preserving port, path, and query."""
    parsed   = urlparse(rtsp_url)
    port_str = f":{parsed.port}" if parsed.port and parsed.port != 554 else (
        ":554" if parsed.port == 554 else ""
    )
    userinfo = f"{parsed.username}:{parsed.password}@" if parsed.username else ""
    netloc   = f"{userinfo}{new_host}{port_str}"
    return urlunparse(parsed._replace(netloc=netloc))


def discover_camera_ip(original_rtsp: str, camera_id: str) -> Optional[str]:
    """
    Attempt to find the camera at a new IP when original_rtsp fails.
    Strategy:
      1. ONVIF WS-Discovery multicast
      2. Port-554 subnet scan fallback
      3. Test each candidate with the same RTSP path
    Returns new full RTSP URL on success, None otherwise.
    """
    parsed = urlparse(original_rtsp)
    old_ip = parsed.hostname or ""

    # Scan the CAMERA's subnet, taken from its last known IP — not the subnet of
    # whichever interface happens to hold the default route.
    #
    # _get_local_subnet() asks the OS which source address it would use to reach
    # 8.8.8.8, i.e. the default-route interface. On a Pi whose camera sits on an
    # isolated wired segment while the internet arrives over WiFi, that is the
    # WRONG interface: discovery scanned 10.85.2.0/24 (WiFi) while the camera
    # lived on 192.168.8.0/24 (eth0), so it could never find it and every
    # re-discovery reported "no candidates" no matter how long it ran.
    #
    # The camera's last known address is the far better hint: cameras get a new
    # DHCP lease on reboot but stay on the same segment.
    subnet = ".".join(old_ip.split(".")[:3]) if old_ip.count(".") == 3 else _get_local_subnet()

    log.info("[%s] 🔍 Auto-discovering camera (last known IP: %s) …", camera_id, old_ip)

    # Step 1: ONVIF
    candidates = _onvif_discover()
    log.info("[%s] ONVIF: %d device(s) responded%s",
             camera_id, len(candidates),
             f": {candidates}" if candidates else " (none or multicast blocked)")

    # Skip hosts that recently failed THIS camera's RTSP login. Since 2026-11-17
    # both cameras share one router, and the scan stops at its first batch with
    # a hit: Camera A (.115) answered first, failed Camera B's password, and
    # Camera B at .116 was never reached — every cycle, indefinitely.
    now = time.monotonic()
    for ip, t in list(_REJECTED_RTSP.items()):
        if now - t > REJECTED_RTSP_TTL:
            del _REJECTED_RTSP[ip]
    skip = {old_ip, *_REJECTED_RTSP}
    candidates = [ip for ip in candidates if ip not in skip]

    # Step 2: Port scan — merge new hits
    log.info("[%s] Scanning %s.0/24 for port 554 …", camera_id, subnet)
    scan_hits = _scan_subnet_for_rtsp(subnet, skip)
    log.info("[%s] Port scan: %d host(s) with port 554 open%s",
             camera_id, len(scan_hits),
             f": {scan_hits}" if scan_hits else "")
    for ip in scan_hits:
        if ip not in candidates:
            candidates.append(ip)

    # Drop the old (dead) IP — we know it doesn't work
    candidates = [ip for ip in candidates if ip != old_ip]

    if not candidates:
        log.warning("[%s] ❌ Auto-discovery: no candidates found on %s.0/24", camera_id, subnet)
        return None

    # Step 3: Test each candidate
    for ip in candidates:
        new_url = _replace_rtsp_host(original_rtsp, ip)
        log.info("[%s] Testing %s …", camera_id, new_url)
        if _test_rtsp_url(new_url):
            log.info("[%s] ✅ Camera found at new IP: %s → %s", camera_id, ip, new_url)
            return new_url
        log.info("[%s] %s: RTSP refused this camera's login — skipping it for %d min",
                 camera_id, ip, REJECTED_RTSP_TTL // 60)
        _REJECTED_RTSP[ip] = time.monotonic()

    log.warning("[%s] ❌ Auto-discovery: none of the %d candidate(s) responded to RTSP",
                camera_id, len(candidates))
    return None


async def persist_discovered_rtsp_url(
    session: aiohttp.ClientSession, node_url: str, camera_id: str, new_url: str
) -> None:
    """
    Save a newly auto-discovered RTSP URL back to Node so seed.ts's hardcoded
    default stops being the thing that matters — the DB becomes the source of
    truth for "where is this camera right now" instead of a static config
    value that drifts whenever DHCP reassigns the camera's IP.
    Best-effort: failure here just means the next restart re-discovers.
    """
    try:
        async with session.put(
            f"{node_url.rstrip('/')}/api/cameras/{camera_id}",
            json={"rtsp_url": new_url},
            timeout=aiohttp.ClientTimeout(total=NODE_TIMEOUT),
        ) as resp:
            if resp.status == 200:
                log.info("[%s] Persisted discovered RTSP URL to Node: %s", camera_id, new_url)
            else:
                log.warning("[%s] Failed to persist discovered RTSP URL (status %d)",
                            camera_id, resp.status)
    except Exception as exc:
        log.warning("[%s] Failed to persist discovered RTSP URL: %s", camera_id, exc)


# ── Night-vision / IR auto-switching (ONVIF) ──────────────────────────────────
# Brings the legacy camera_reboot_autostart_setup.sh's set_ir_auto_all.py
# behavior (which never made it into this repo — only referenced from that
# script) into the production camera_sender.py path. Opt-in via --ir-auto:
# untested against real camera hardware (no ONVIF access in this environment),
# so it's strictly best-effort — any failure just logs a warning and the main
# capture/detect/forward pipeline continues unaffected.

def set_ir_auto(host: str, port: int, user: str, password: str, camera_id: str) -> bool:
    """
    Set the camera's IR-cut filter to AUTO (day/night auto-switching) via the
    ONVIF Imaging service. Synchronous/blocking (zeep SOAP calls) — call this
    from a thread executor, not directly on the event loop.
    Returns True on success.
    """
    if not _ONVIF_OK:
        log.warning("[%s] --ir-auto requested but onvif-zeep is not installed "
                    "(pip install onvif-zeep) — skipping IR auto-switch", camera_id)
        return False
    try:
        cam = ONVIFCamera(host, port, user, password)
        media = cam.create_media_service()
        profiles = media.GetProfiles()
        if not profiles:
            log.warning("[%s] ONVIF: no media profiles returned — skipping IR auto-switch", camera_id)
            return False
        video_source_token = profiles[0].VideoSourceConfiguration.SourceToken

        imaging = cam.create_imaging_service()
        settings = imaging.GetImagingSettings({"VideoSourceToken": video_source_token})
        if hasattr(settings, "IrCutFilter"):
            settings.IrCutFilter = "AUTO"
            imaging.SetImagingSettings({
                "VideoSourceToken": video_source_token,
                "ImagingSettings": settings,
                "ForcePersistence": True,
            })
            log.info("[%s] ONVIF: IR-cut filter set to AUTO", camera_id)
            return True
        log.warning("[%s] ONVIF: camera does not expose IrCutFilter setting", camera_id)
        return False
    except Exception as exc:
        log.warning("[%s] ONVIF IR auto-switch failed (non-fatal, continuing): %s",
                    camera_id, exc)
        return False


# ── Frame capture (synchronous — runs in thread) ─────────────────────────────
def open_capture(rtsp_url: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open RTSP stream: {rtsp_url}")
    log.info("Opened stream: %s", rtsp_url)
    return cap


def encode_jpeg(frame) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def encode_live(frame) -> bytes:
    """JPEG for the live view only, downscaled to LIVE_WIDTH.

    The live view was ~70% of each Pi's upload (measured 2026-11-03: Pi 4
    138 of 199 KB/s, Pi 5 117 of 164 KB/s) at ~38 KB per 640x480 night frame.
    480x360 measured 19.9 KB at the same quality, and since the push is
    ack-paced, halving the frame roughly doubles the live frame rate on the
    same link. JPEG quality barely helped (q35 only -8%: night noise). The AI
    still gets the full-resolution frame from encode_jpeg; the dashboard places
    boxes as percentages, so they still line up on the smaller picture.
    """
    h, w = frame.shape[:2]
    if LIVE_WIDTH and w > LIVE_WIDTH:
        frame = cv2.resize(frame, (LIVE_WIDTH, round(h * LIVE_WIDTH / w)),
                           interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


# ── AI service POST ───────────────────────────────────────────────────────────
async def post_frame(
    session: aiohttp.ClientSession,
    ai_url: str,
    camera_id: str,
    jpeg_bytes: bytes,
    pixels_per_meter: float = 0.0,
    speed_limit: float = 0.0,
    confidence_threshold: Optional[float] = None,
    homography_points: Optional[dict] = None,
    captured_at: Optional[float] = None,
) -> dict:
    data = aiohttp.FormData()
    data.add_field("camera_id", camera_id)
    if captured_at is not None:
        # Capture time, so the AI's tracker measures speed over the real time
        # between frames rather than their (jittery) arrival times.
        data.add_field("captured_at", f"{captured_at:.3f}")
    data.add_field("image", jpeg_bytes, filename="frame.jpg", content_type="image/jpeg")
    if pixels_per_meter > 0:
        data.add_field("pixels_per_meter", str(pixels_per_meter))
    if speed_limit > 0:
        data.add_field("speed_limit", str(speed_limit))
    if confidence_threshold is not None:
        data.add_field("confidence_threshold", str(confidence_threshold))
    if homography_points:
        # Perspective-corrected speed — takes priority over pixels_per_meter
        # in the AI service when present (see traffic_detector.py).
        data.add_field("homography_points", json.dumps(homography_points))
    async with session.post(
        f"{ai_url}/api/detect",
        data=data,
        timeout=aiohttp.ClientTimeout(total=AI_TIMEOUT),
    ) as resp:
        resp.raise_for_status()
        return await resp.json()


def _log_detections(camera_id: str, result: dict):
    incidents = result.get("incidents", [])
    if incidents:
        log.warning("[%s] INCIDENT (not forwarded — no --node): %s", camera_id, incidents)
    vehicles = result.get("detections", [])
    if vehicles:
        log.debug("[%s] %d vehicle(s) detected", camera_id, len(vehicles))


# ── Main loop ─────────────────────────────────────────────────────────────────
async def run(
    camera_id: str,
    rtsp_url: str,
    ai_url: str,
    node_url: Optional[str],
    pixels_per_meter: float,
    speed_limit: float,
    confidence: float,
    ir_auto: bool = False,
    onvif_port: int = 80,
    onvif_user: str = "",
    onvif_pass: str = "",
    record: bool = False,
    record_dir: str = "~/roadsentinel/recordings",
    record_segment_secs: float = 300.0,
    adaptive_sampling: bool = True,
    discovery: bool = True,
    live_sync: bool = False,
):
    stats    = Stats(camera_id)
    shutdown = asyncio.Event()

    if ir_auto:
        onvif_host = urlparse(rtsp_url).hostname or ""
        if onvif_host:
            await asyncio.get_event_loop().run_in_executor(
                None, set_ir_auto, onvif_host, onvif_port, onvif_user, onvif_pass, camera_id
            )

    def _handle_signal(*_):
        log.info("[%s] Shutdown signal received", camera_id)
        shutdown.set()

    loop = asyncio.get_running_loop()
    try:
        loop.add_signal_handler(signal.SIGTERM, _handle_signal)
        loop.add_signal_handler(signal.SIGINT,  _handle_signal)
    except NotImplementedError:
        pass  # Windows (server-side ingest): stopping the task ends the process

    ai_connector   = aiohttp.TCPConnector(limit=AI_IN_FLIGHT, keepalive_timeout=30)
    node_connector = aiohttp.TCPConnector(limit=10, keepalive_timeout=30)
    # Recording uploads get their own pool. They used ai_session, whose limit=2
    # pool a 19 MB segment held for minutes on 4G, so detection requests queued
    # behind video uploads (Camera A: AI errors 0 -> 39 and nothing analysed
    # for ~2 min during an upload, 2026-10-27).
    upload_connector = aiohttp.TCPConnector(limit=1, keepalive_timeout=30)

    async with aiohttp.ClientSession(connector=ai_connector) as ai_session, \
               aiohttp.ClientSession(connector=upload_connector) as upload_session:
        async with aiohttp.ClientSession(connector=node_connector) as node_session:
            forwarder: Optional[NodeForwarder] = None
            homography_points: Optional[dict] = None
            if node_url:
                cam_cfg = await fetch_camera_config(node_session, node_url, camera_id)
                if cam_cfg.get("pixels_per_meter"):
                    pixels_per_meter = float(cam_cfg["pixels_per_meter"])
                if cam_cfg.get("speed_limit"):
                    speed_limit = float(cam_cfg["speed_limit"])
                if cam_cfg.get("detection_confidence"):
                    confidence = float(cam_cfg["detection_confidence"])
                if cam_cfg.get("homography_points"):
                    homography_points = cam_cfg["homography_points"]
                    log.info("[%s] Perspective calibration found — using homography-corrected speed",
                              camera_id)

                forwarder = NodeForwarder(node_url, camera_id, node_session,
                                          confidence_threshold=confidence)
                log.info("[%s] Node forwarding → %s  ppm=%.1f  limit=%.0f  conf=%.2f",
                         camera_id, node_url, pixels_per_meter, speed_limit, confidence)
                await forwarder.connect_socketio()
            else:
                log.warning("[%s] --node not set — detections NOT saved to DB", camera_id)

            recorder: Optional[Recorder] = None
            if record:
                recorder = Recorder(
                    camera_id=camera_id,
                    ai_url=ai_url,
                    node_url=node_url,
                    ai_session=upload_session,  # uploads only — see upload_connector
                    node_session=node_session if node_url else None,
                    record_dir=os.path.expanduser(record_dir),
                    segment_secs=record_segment_secs,
                    fps=TARGET_FPS,
                )
                log.info("[%s] Recording enabled → %s (%.0fs segments)",
                         camera_id, os.path.expanduser(record_dir), record_segment_secs)

            # On-demand clips are available whenever Node is reachable, whether
            # or not continuous --record is on — it is the admin's manual
            # "grab footage now" button, independent of background recording.
            clip: Optional[ClipController] = None
            if node_url:
                clip = ClipController(
                    camera_id=camera_id,
                    ai_url=ai_url,
                    node_url=node_url,
                    ai_session=upload_session,  # uploads only — see upload_connector
                    node_session=node_session,
                    record_dir=os.path.expanduser(record_dir),
                    fps=TARGET_FPS,
                )

                async def clip_poll_loop():
                    # Separate from the capture loop so a slow Node GET never
                    # stalls frame timing; all clip writes still happen in the
                    # capture loop below.
                    while not shutdown.is_set():
                        if clip:
                            await clip.poll()
                        await asyncio.sleep(CLIP_POLL_INTERVAL)

                asyncio.create_task(clip_poll_loop())

            # Frame push loop. Up to PUSH_IN_FLIGHT frames await Node's ack at
            # once. With exactly one (stop-and-wait), each frame cost a full
            # round trip, capping the live view at 1/RTT: measured 4.3 and
            # 3.9 fps at ~163/187 ms RTT once smaller frames had freed the
            # upload (2026-11-03). Two in flight lets the link carry about
            # twice that while still bounding the backlog to two frames, so
            # lag cannot build up. Socket.IO writes go out over one ordered
            # connection in call order, so frames still arrive in capture order.
            frame_q: asyncio.Queue = asyncio.Queue(maxsize=1)
            last_frame_push = 0.0
            push_slots = asyncio.Semaphore(PUSH_IN_FLIGHT)

            async def push_one(jpeg: bytes):
                try:
                    await forwarder._push_raw(jpeg)
                except Exception as exc:
                    log.debug("[%s] Frame push error: %s", camera_id, exc)
                finally:
                    push_slots.release()

            async def frame_push_loop():
                while not shutdown.is_set():
                    try:
                        jpeg = await asyncio.wait_for(frame_q.get(), timeout=1.0)
                    except asyncio.TimeoutError:
                        continue
                    if not forwarder:
                        continue
                    await push_slots.acquire()
                    asyncio.create_task(push_one(jpeg))

            asyncio.create_task(frame_push_loop())

            playout: Optional[Playout] = None
            if live_sync and forwarder:
                playout = Playout()
                playout.camera_id = camera_id
                asyncio.create_task(playout.run(forwarder._push_raw, shutdown))

            consecutive_failures = 0

            while not shutdown.is_set():
                # ── Open / re-open camera ────────────────────────────────────
                try:
                    cap = await asyncio.get_event_loop().run_in_executor(
                        None, open_capture, rtsp_url
                    )
                    consecutive_failures = 0  # reset on success
                except Exception as exc:
                    consecutive_failures += 1
                    log.error("[%s] Camera open failed (%d): %s",
                              camera_id, consecutive_failures, exc)

                    # Trigger auto-discovery after N consecutive failures. Off
                    # for the server-side ingest: it reads through the Pi's
                    # relay, which finds the camera on the camera's own LAN.
                    if discovery and consecutive_failures >= DISCOVERY_AFTER_FAILURES:
                        log.info("[%s] %d consecutive failures — starting auto-discovery …",
                                 camera_id, consecutive_failures)
                        new_url = await asyncio.get_event_loop().run_in_executor(
                            None, discover_camera_ip, rtsp_url, camera_id
                        )
                        if new_url and new_url != rtsp_url:
                            log.info("[%s] Switching RTSP URL: %s → %s",
                                     camera_id, rtsp_url, new_url)
                            rtsp_url = new_url
                            consecutive_failures = 0
                            if node_url:
                                await persist_discovered_rtsp_url(
                                    node_session, node_url, camera_id, new_url
                                )
                        else:
                            log.warning("[%s] Discovery found nothing — retrying original URL",
                                        camera_id)
                            # Back off a bit longer after failed discovery
                            await asyncio.sleep(RECONNECT_WAIT * 3)
                            continue

                    await asyncio.sleep(RECONNECT_WAIT)
                    continue

                log.info("[%s] Streaming → AI:%s", camera_id, ai_url)

                # AI runs as a fire-and-forget background task so it never
                # blocks the frame-read loop. Up to AI_IN_FLIGHT at once: with
                # one, each analysed frame cost a full round trip (~1 fps per
                # camera on the hotspot), too few for the tracker to measure
                # speed. Frames carry their capture time, and the tracker
                # ignores one older than what it already holds, so two in
                # flight arriving out of order cannot corrupt a track.
                ai_inflight = 0
                sampler = AdaptiveSampler(enabled=adaptive_sampling)

                last_boxes: list = []
                last_boxes_at = 0.0

                def live_frame(frame, boxes) -> bytes:
                    return encode_live(draw_boxes(frame, boxes))

                async def ai_task(jpeg_bytes: bytes, captured_at: float,
                                  frame=None, pts: Optional[float] = None):
                    nonlocal ai_inflight, last_boxes, last_boxes_at
                    try:
                        result = await post_frame(
                            ai_session, ai_url, camera_id, jpeg_bytes,
                            pixels_per_meter=pixels_per_meter,
                            speed_limit=speed_limit,
                            confidence_threshold=confidence,
                            homography_points=homography_points,
                            captured_at=captured_at,
                        )
                        stats.record_send(True)
                        if playout is not None and frame is not None:
                            # Boxes drawn on the very frame they were detected
                            # in, so they move with the vehicle instead of a
                            # frame behind it. Before forwarding to Node, which
                            # is slower and not needed for the picture.
                            last_boxes, last_boxes_at = boxes_of(result), time.monotonic()
                            playout.add(pts, await asyncio.get_event_loop().run_in_executor(
                                None, live_frame, frame, last_boxes))
                        # Parked vehicles and unconfirmed boxes are ignored
                        # everywhere but the forwarder (which posts the
                        # stationary marker): no burned-in box, no "vehicle
                        # active" sampling.
                        seen = dict(result, detections=[
                            d for d in result.get("detections") or []
                            if is_traffic(d)])
                        sampler.note_result(seen)
                        if recorder:
                            recorder.note_result(seen)
                        if clip:
                            clip.note_result(seen)
                        if forwarder:
                            await forwarder.handle(result)
                        else:
                            _log_detections(camera_id, result)
                    except Exception as exc:
                        log.debug("[%s] AI POST error: %s", camera_id, exc)
                        stats.record_send(False)
                        if playout is not None and frame is not None:
                            playout.add(pts, await asyncio.get_event_loop().run_in_executor(
                                None, live_frame, frame, []))
                    finally:
                        ai_inflight -= 1

                if playout is not None:
                    playout.reset()
                # Camera clock for this connection: first frame's arrival minus
                # its PTS. Speeds then use the camera's own frame spacing, not
                # bursty network arrival times.
                clock_anchor: Optional[float] = None
                last_pts = -1.0

                try:
                    while not shutdown.is_set():
                        frame_start = time.monotonic()

                        ret, frame = await asyncio.get_event_loop().run_in_executor(
                            None, cap.read
                        )
                        captured_at = time.time()
                        if not ret or frame is None:
                            log.warning("[%s] Frame read failed — reconnecting", camera_id)
                            break

                        pts = None
                        if live_sync:
                            arrival = captured_at
                            pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                            if clock_anchor is None or pts < last_pts or pts > last_pts + 5:
                                if clock_anchor is not None and playout is not None:
                                    playout.reset()  # PTS jumped: treat as a new stream
                                clock_anchor = arrival - pts
                            last_pts = pts
                            captured_at = clock_anchor + pts
                            if playout is not None:
                                playout.note(pts, arrival)

                        if recorder:
                            recorder.add_frame(frame)
                            await recorder.maybe_rotate()

                        if clip:
                            clip.add_frame(frame)
                            await clip.maybe_finish()

                        try:
                            jpeg = await asyncio.get_event_loop().run_in_executor(
                                None, encode_jpeg, frame
                            )
                        except Exception as exc:
                            log.warning("[%s] Encode error: %s", camera_id, exc)
                            stats.record_drop()
                            continue

                        # Enqueue latest frame for sequential push (drops stale if busy)
                        if forwarder and playout is None:
                            _now = time.monotonic()
                            # 0.75x tolerance: the camera also runs at ~30 fps, so
                            # frame gaps jitter around exactly FRAME_PUSH_INTERVAL.
                            # A strict >= rejected every frame that arrived a hair
                            # early — measured 15.0 fps reaching Node from a 30 fps
                            # camera (2026-10-27).
                            # Encode the live frame only when the push loop has
                            # taken the previous one: the push is ack-paced, so on
                            # a slow link most frames would be encoded only to be
                            # replaced before they were sent.
                            if (frame_q.empty() and
                                    _now - last_frame_push >= FRAME_PUSH_INTERVAL * 0.75):
                                last_frame_push = _now
                                try:
                                    live = await asyncio.get_event_loop().run_in_executor(
                                        None, encode_live, frame)
                                    frame_q.put_nowait(live)
                                except (asyncio.QueueFull, RuntimeError):
                                    pass

                        # Send to AI only if the previous request finished AND the
                        # adaptive sampler says this frame is due (always true while
                        # a vehicle was seen recently; throttled during idle stretches).
                        if ai_inflight < AI_IN_FLIGHT and sampler.should_sample():
                            ai_inflight += 1
                            asyncio.create_task(ai_task(jpeg, captured_at, frame, pts))
                        else:
                            stats.record_drop()
                            if playout is not None:
                                # Not analysed (AI busy): still shown, with the
                                # latest boxes while they are fresh.
                                boxes = last_boxes if time.monotonic() - last_boxes_at < 0.5 else []
                                playout.add(pts, await asyncio.get_event_loop().run_in_executor(
                                    None, live_frame, frame, boxes))

                        stats.log_if_due()

                        if live_sync:
                            continue  # cap.read() already paces at the camera's rate

                        elapsed = time.monotonic() - frame_start
                        sleep_t = FRAME_INTERVAL - elapsed
                        if sleep_t > 0:
                            await asyncio.sleep(sleep_t)
                        else:
                            stats.record_drop()

                finally:
                    cap.release()
                    log.info("[%s] Camera released", camera_id)
                    if recorder:
                        # Finalize whatever was captured this session rather than
                        # losing it or leaving a writer open across a reconnect gap.
                        await recorder.close()
                    if clip:
                        # A clip interrupted by a stream drop is finalized with
                        # what it captured, rather than left holding an open
                        # writer across the reconnect gap.
                        await clip.close()

                if not shutdown.is_set():
                    log.info("[%s] Reconnecting in %.0fs…", camera_id, RECONNECT_WAIT)
                    await asyncio.sleep(RECONNECT_WAIT)

    if recorder:
        await recorder.close()
    if clip:
        await clip.close()
    if forwarder:
        await forwarder.disconnect_socketio()
    log.info("[%s] Stopped. sent=%d errors=%d dropped=%d",
             camera_id, stats.sent, stats.errors, stats.dropped)


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    global TARGET_FPS, FRAME_INTERVAL, JPEG_QUALITY, LIVE_WIDTH, AI_IN_FLIGHT

    parser = argparse.ArgumentParser(
        description="Road Sentinel camera frame sender — Pi 4 & Pi 5",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Camera A (Pi 4) — full pipeline
  python3 camera_sender.py \\
      --camera-id CAM-A-001 \\
      --rtsp rtsp://192.168.8.104:554/cam/realmonitor?channel=1&subtype=1 \\
      --ai   http://192.168.8.50:8000 \\
      --node http://192.168.8.50:3001

  # Camera B (Pi 5) — full pipeline
  python3 camera_sender.py \\
      --camera-id CAM-B-002 \\
      --rtsp rtsp://192.168.8.108:554/cam/realmonitor?channel=1&subtype=1 \\
      --ai   http://192.168.8.50:8000 \\
      --node http://192.168.8.50:3001

IMPORTANT: --camera-id must match cameras.id in the MySQL table.
Camera config (pixels_per_meter, speed_limit, detection_confidence) is fetched
from Node at startup and overrides the CLI defaults.

Auto-discovery: if the camera is unreachable for 3 consecutive attempts, the
script automatically runs ONVIF WS-Discovery (multicast) and a port-554 subnet
scan to locate the camera's new DHCP IP, then switches the RTSP URL silently.
        """
    )
    parser.add_argument("--camera-id", required=True,
                        help="Camera ID — must match cameras.id in MySQL")
    parser.add_argument("--rtsp",      required=True,
                        help="RTSP URL of the IP camera")
    parser.add_argument("--ai",        default="http://localhost:8000",
                        help="AI service base URL (default: http://localhost:8000)")
    parser.add_argument("--node",      default=None,
                        help="Node service URL for DB forwarding (e.g. http://localhost:3001)")
    parser.add_argument("--fps",       type=int,   default=TARGET_FPS,
                        help=f"Target capture FPS (default: {TARGET_FPS})")
    parser.add_argument("--live-width", type=int, default=LIVE_WIDTH,
                        help=f"Live-view frame width, 0 = full size (default: {LIVE_WIDTH})")
    parser.add_argument("--quality",   type=int,   default=JPEG_QUALITY,
                        help=f"JPEG quality 1-100 (default: {JPEG_QUALITY})")
    parser.add_argument("--ppm",       type=float, default=25.5,
                        help="Pixels per meter for speed calc (default: 25.5, overridden by DB)")
    parser.add_argument("--speed-limit", type=float, default=60.0,
                        help="Speed limit km/h for speeding detection (default: 60, overridden by DB)")
    parser.add_argument("--confidence", type=float, default=0.6,
                        help="Min incident confidence to forward (default: 0.6, overridden by DB)")
    parser.add_argument("--ir-auto", action="store_true",
                        help="Set the camera's IR-cut filter to AUTO (day/night switching) via "
                             "ONVIF once at startup. Requires `pip install onvif-zeep`. Best-effort — "
                             "untested against real camera hardware; failures are logged and non-fatal.")
    parser.add_argument("--onvif-port", type=int, default=80,
                        help="ONVIF service port (default: 80; host is taken from --rtsp)")
    parser.add_argument("--onvif-user", default="",
                        help="ONVIF username, if the camera requires auth")
    parser.add_argument("--onvif-pass", default="",
                        help="ONVIF password, if the camera requires auth")
    parser.add_argument("--record", action="store_true",
                        help="Record local video segments and upload each finished segment to "
                             "the AI service's storage, registering it with Node's recordings "
                             "table. Off by default — untested against real camera hardware.")
    parser.add_argument("--record-dir", default="~/roadsentinel/recordings",
                        help="Local staging directory for in-progress segments (default: "
                             "~/roadsentinel/recordings) — deleted after each segment uploads")
    parser.add_argument("--record-segment-secs", type=float, default=300.0,
                        help="Recording segment length in seconds (default: 300 = 5 min)")
    parser.add_argument("--no-adaptive-sampling", action="store_true",
                        help="Disable adaptive AI sampling — always sample every eligible frame "
                             "regardless of recent activity (default: adaptive sampling is ON, "
                             "throttling AI calls during idle/no-vehicle stretches to cut load; "
                             "never affects the live-view frame rate, and always samples at full "
                             "rate while a vehicle has been seen recently)")
    parser.add_argument("--no-discovery", action="store_true",
                        help="Never scan this machine's LAN for the camera. For the "
                             "server-side ingest, which reads through a Pi's camera_relay.py.")
    parser.add_argument("--live-sync", action="store_true",
                        help="Server-side ingest mode: analyse every frame, draw each "
                             "frame's own boxes into the live view, and play it out "
                             "smoothly by camera time (see Playout).")
    parser.add_argument("--ai-in-flight", type=int, default=AI_IN_FLIGHT,
                        help=f"AI requests at once (default: {AI_IN_FLIGHT})")
    args = parser.parse_args()

    AI_IN_FLIGHT   = args.ai_in_flight
    TARGET_FPS     = args.fps
    FRAME_INTERVAL = 1.0 / TARGET_FPS
    JPEG_QUALITY   = args.quality
    LIVE_WIDTH     = args.live_width

    log.info("Road Sentinel Camera Sender")
    log.info("  camera_id : %s", args.camera_id)
    log.info("  rtsp      : %s", args.rtsp)
    log.info("  ai_url    : %s", args.ai)
    log.info("  node_url  : %s", args.node or "(disabled)")
    log.info("  target_fps: %d", TARGET_FPS)
    log.info("  jpeg_q    : %d%%", JPEG_QUALITY)
    log.info("  live_width: %s", LIVE_WIDTH or "full")
    log.info("  ppm       : %.1f (may be overridden by Node DB)", args.ppm)
    log.info("  speed_lim : %.0f km/h (may be overridden by Node DB)", args.speed_limit)
    log.info("  confidence: %.2f (may be overridden by Node DB)", args.confidence)
    log.info("  discovery : after %d consecutive failures", DISCOVERY_AFTER_FAILURES)

    asyncio.run(run(
        camera_id        = args.camera_id,
        rtsp_url         = args.rtsp,
        ai_url           = args.ai,
        node_url         = args.node,
        pixels_per_meter = args.ppm,
        speed_limit      = args.speed_limit,
        confidence       = args.confidence,
        ir_auto          = args.ir_auto,
        onvif_port       = args.onvif_port,
        onvif_user       = args.onvif_user,
        onvif_pass       = args.onvif_pass,
        record               = args.record,
        record_dir           = args.record_dir,
        record_segment_secs  = args.record_segment_secs,
        adaptive_sampling    = not args.no_adaptive_sampling,
        discovery            = not args.no_discovery,
        live_sync            = args.live_sync,
    ))


if __name__ == "__main__":
    main()

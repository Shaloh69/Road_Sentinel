#!/usr/bin/env python3
"""
Road Sentinel — camera relay (Pi side of the server-side ingest)

Forwards TCP port 8554 on this Pi to the camera's RTSP port 554, byte for
byte. The server (irm-pc) opens the camera's stream THROUGH this relay:

    rtsp://USER:PASS@<pi-tailscale-ip>:8554/cam/realmonitor?channel=1&subtype=1

and runs camera_sender.py --live-sync itself, next to the AI.

Why (2026-11-28): the Pi used to decode the stream and upload JPEGs, which on
the hotspot links reached 1-2 fps (Pi 4 measured 99-293 KB/s up). The
camera's own H.264 substream is 640x480 at 15 fps in ~38 KB/s, so passing it
through untouched carries all 15 fps; measured 16.2 fps read on irm-pc through
this relay, over a DERP-relayed hotspot.

RTSP over TCP (interleaved) carries the control requests and the video on the
one connection, so a plain TCP forward is enough; nothing is decoded here.

The camera's DHCP address changes on reboot. When it stops answering, or a
session ends suspiciously fast (e.g. another device now holds the old address
and refuses this camera's login), the relay re-runs camera_sender's discovery
on the camera LAN and forwards to the new address.

Only Tailscale peers (100.64.0.0/10) and localhost may connect.
"""

import argparse
import asyncio
import ipaddress
import logging
import os
import socket
import time
from pathlib import Path
from urllib.parse import urlparse

# Discovery lives in camera_sender (same directory, same venv on the Pis).
from camera_sender import _replace_rtsp_host, _test_rtsp_url, discover_camera_ip

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [cam_relay] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("cam_relay")

ALLOWED = [ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("127.0.0.0/8")]
CONNECT_TIMEOUT = 5.0
SHORT_SESSION = 10.0     # a session shorter than this suggests the camera refused it
BUF = 64 * 1024


class Relay:
    def __init__(self, camera_id: str, rtsp_url: str, state_file: Path):
        self.camera_id = camera_id
        self.rtsp_url = rtsp_url
        self.state_file = state_file
        self.lock = asyncio.Lock()
        saved = state_file.read_text().strip() if state_file.exists() else ""
        if saved:
            self.rtsp_url = _replace_rtsp_host(rtsp_url, saved)
        self.host = urlparse(self.rtsp_url).hostname

    def _set_host(self, url: str) -> None:
        self.rtsp_url = url
        self.host = urlparse(url).hostname
        try:
            self.state_file.write_text(self.host)
        except OSError:
            pass
        log.info("[%s] forwarding to camera at %s", self.camera_id, self.host)

    async def verify(self, reason: str) -> None:
        """Check the camera still answers (with ITS login) at self.host; if
        not, rediscover. Serialised so concurrent sessions share one scan."""
        async with self.lock:
            loop = asyncio.get_running_loop()
            if await loop.run_in_executor(None, _test_rtsp_url, self.rtsp_url):
                return
            log.warning("[%s] camera not answering at %s (%s) — rediscovering",
                        self.camera_id, self.host, reason)
            new_url = await loop.run_in_executor(
                None, discover_camera_ip, self.rtsp_url, self.camera_id)
            if new_url:
                self._set_host(new_url)

    async def pipe(self, reader, writer) -> None:
        try:
            while True:
                data = await reader.read(BUF)
                if not data:
                    break
                writer.write(data)
                await writer.drain()
        except (ConnectionError, OSError):
            pass
        finally:
            try:
                writer.close()
            except Exception:
                pass

    async def handle(self, creader, cwriter) -> None:
        peer = cwriter.get_extra_info("peername")[0]
        if not any(ipaddress.ip_address(peer) in n for n in ALLOWED):
            log.warning("[%s] refused connection from %s", self.camera_id, peer)
            cwriter.close()
            return
        try:
            sreader, swriter = await asyncio.wait_for(
                asyncio.open_connection(self.host, 554), CONNECT_TIMEOUT)
        except (OSError, asyncio.TimeoutError) as exc:
            log.warning("[%s] cannot reach camera %s:554 (%s)", self.camera_id, self.host, exc)
            cwriter.close()
            asyncio.create_task(self.verify("connect failed"))
            return
        for w in (cwriter, swriter):
            sock = w.get_extra_info("socket")
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        started = time.monotonic()
        log.info("[%s] session from %s -> %s", self.camera_id, peer, self.host)
        await asyncio.gather(self.pipe(creader, swriter), self.pipe(sreader, cwriter))
        lasted = time.monotonic() - started
        log.info("[%s] session from %s ended after %.0fs", self.camera_id, peer, lasted)
        if lasted < SHORT_SESSION:
            asyncio.create_task(self.verify(f"session lasted {lasted:.1f}s"))


async def main_async(args) -> None:
    state = Path(os.path.expanduser(args.state_dir)) / f"relay_{args.camera_id}.host"
    state.parent.mkdir(parents=True, exist_ok=True)
    relay = Relay(args.camera_id, args.rtsp, state)
    log.info("[%s] relay :%d -> camera %s:554", args.camera_id, args.port, relay.host)
    await relay.verify("startup")
    server = await asyncio.start_server(relay.handle, args.listen, args.port)
    async with server:
        await server.serve_forever()


def main() -> None:
    p = argparse.ArgumentParser(description="Forward this Pi's :8554 to the camera's RTSP :554")
    p.add_argument("--camera-id", required=True)
    p.add_argument("--rtsp", required=True,
                   help="The camera's own RTSP URL (with login); used to find and verify it")
    p.add_argument("--listen", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8554)
    p.add_argument("--state-dir", default="~/roadsentinel",
                   help="Where the last known camera address is kept across restarts")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()

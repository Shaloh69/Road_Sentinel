#!/usr/bin/env python3
"""
Road Sentinel — read or set a camera's stream frame rate over ONVIF.

The server-side ingest analyses every frame the camera's substream delivers
(camera_sender --live-sync paces on cap.read()), so the camera's own encoder
setting IS the analysed frame rate. These Dahua-OEM cameras have no web page
(port 80 is ONVIF only), so this script changes it with ONVIF Media:
SetVideoEncoderConfiguration -> RateControl.FrameRateLimit.

Run it on the Pi (the only host on the camera's LAN), with the same RTSP URL
the relay/sender uses. Read-only unless --set is given:

    python3 set_camera_fps.py --rtsp 'rtsp://admin:PW@192.168.8.103:554/...'
    python3 set_camera_fps.py --rtsp '...' --set 12

Measured 2026-11-30: these cameras' substream allows 1-15 fps (it ships at 15);
only the main stream (1280x720 and up) reaches 25.

It makes ONE authenticated attempt per request and stops on any auth error:
Dahua locks the account after repeated bad logins (see docs).

Stdlib only, so it runs in any Python 3 on the Pi.
"""

import argparse
import base64
import datetime as dt
import hashlib
import os
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from urllib.parse import urlparse

NS = {
    "s":   "http://www.w3.org/2003/05/soap-envelope",
    "tds": "http://www.onvif.org/ver10/device/wsdl",
    "trt": "http://www.onvif.org/ver10/media/wsdl",
    "tt":  "http://www.onvif.org/ver10/schema",
}
WSSE = ("http://docs.oasis-open.org/wss/2004/01/"
        "oasis-200401-wss-wssecurity-secext-1.0.xsd")
WSU = ("http://docs.oasis-open.org/wss/2004/01/"
       "oasis-200401-wss-wssecurity-utility-1.0.xsd")
DIGEST = ("http://docs.oasis-open.org/wss/2004/01/"
          "oasis-200401-wss-username-token-profile-1.0#PasswordDigest")

for prefix, uri in NS.items():
    ET.register_namespace(prefix, uri)


class AuthError(RuntimeError):
    pass


class Onvif:
    def __init__(self, host: str, user: str, password: str, port: int = 80,
                 timeout: float = 8.0):
        self.host, self.user, self.password, self.timeout = host, user, password, timeout
        self.hostport = host if port == 80 else f"{host}:{port}"
        self.device_url = f"http://{self.hostport}/onvif/device_service"
        self.media_url = None
        self.clock_offset = dt.timedelta(0)

    def _security(self) -> str:
        # Created must be in the CAMERA's clock, or the digest is rejected.
        created = (dt.datetime.now(dt.timezone.utc) + self.clock_offset).strftime(
            "%Y-%m-%dT%H:%M:%S.000Z")
        nonce = os.urandom(16)
        digest = base64.b64encode(hashlib.sha1(
            nonce + created.encode() + self.password.encode()).digest()).decode()
        return (f'<wsse:Security xmlns:wsse="{WSSE}" xmlns:wsu="{WSU}" s:mustUnderstand="1">'
                f"<wsse:UsernameToken><wsse:Username>{self.user}</wsse:Username>"
                f'<wsse:Password Type="{DIGEST}">{digest}</wsse:Password>'
                f"<wsse:Nonce>{base64.b64encode(nonce).decode()}</wsse:Nonce>"
                f"<wsu:Created>{created}</wsu:Created></wsse:UsernameToken></wsse:Security>")

    def call(self, url: str, body: str, auth: bool = True) -> ET.Element:
        env = (f'<s:Envelope xmlns:s="{NS["s"]}" xmlns:tds="{NS["tds"]}" '
               f'xmlns:trt="{NS["trt"]}" xmlns:tt="{NS["tt"]}">'
               f'<s:Header>{self._security() if auth else ""}</s:Header>'
               f"<s:Body>{body}</s:Body></s:Envelope>")
        req = urllib.request.Request(url, data=env.encode(), headers={
            "Content-Type": "application/soap+xml; charset=utf-8"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return ET.fromstring(r.read())
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")
            if e.code in (400, 401) and ("NotAuthorized" in text or "uthori" in text
                                         or e.code == 401):
                raise AuthError(f"camera refused the login (HTTP {e.code}) — "
                                f"stopping; do not retry in a loop") from None
            raise RuntimeError(f"HTTP {e.code}: {text[:400]}") from None
        except urllib.error.URLError as e:
            raise RuntimeError(f"cannot reach ONVIF at {url}: {e.reason}") from None

    def sync_clock(self) -> None:
        root = self.call(self.device_url, "<tds:GetSystemDateAndTime/>", auth=False)
        u = root.find(".//tt:UTCDateTime", NS)
        if u is None:
            return
        g = lambda path: int(u.find(path, NS).text)
        cam = dt.datetime(g("tt:Date/tt:Year"), g("tt:Date/tt:Month"), g("tt:Date/tt:Day"),
                          g("tt:Time/tt:Hour"), g("tt:Time/tt:Minute"), g("tt:Time/tt:Second"),
                          tzinfo=dt.timezone.utc)
        self.clock_offset = cam - dt.datetime.now(dt.timezone.utc)

    def find_media(self) -> None:
        root = self.call(self.device_url,
                         "<tds:GetCapabilities><tds:Category>Media</tds:Category>"
                         "</tds:GetCapabilities>")
        x = root.find(".//tt:Media/tt:XAddr", NS)
        self.media_url = x.text.strip() if x is not None else f"http://{self.hostport}/onvif/media_service"

    def encoder_configs(self) -> list:
        root = self.call(self.media_url, "<trt:GetVideoEncoderConfigurations/>")
        return root.findall(".//trt:Configurations", NS)

    def fps_range(self, token: str):
        root = self.call(self.media_url,
                         "<trt:GetVideoEncoderConfigurationOptions>"
                         f"<trt:ConfigurationToken>{token}</trt:ConfigurationToken>"
                         "</trt:GetVideoEncoderConfigurationOptions>")
        r = root.find(".//tt:H264/tt:FrameRateRange", NS)
        if r is None:
            return None
        return int(r.find("tt:Min", NS).text), int(r.find("tt:Max", NS).text)

    def set_config(self, cfg: ET.Element) -> None:
        cfg = ET.fromstring(ET.tostring(cfg))   # a copy, renamed for the Set call
        cfg.tag = f"{{{NS['trt']}}}Configuration"
        body = ("<trt:SetVideoEncoderConfiguration>"
                + ET.tostring(cfg).decode()
                + "<trt:ForcePersistence>true</trt:ForcePersistence>"
                "</trt:SetVideoEncoderConfiguration>")
        self.call(self.media_url, body)


def describe(cfg: ET.Element) -> dict:
    t = lambda path: (cfg.find(path, NS).text if cfg.find(path, NS) is not None else "?")
    return {
        "token": cfg.get("token"),
        "name": t("tt:Name"),
        "encoding": t("tt:Encoding"),
        "resolution": f'{t("tt:Resolution/tt:Width")}x{t("tt:Resolution/tt:Height")}',
        "fps": t("tt:RateControl/tt:FrameRateLimit"),
        "bitrate_kbps": t("tt:RateControl/tt:BitrateLimit"),
        "gov": t("tt:H264/tt:GovLength"),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Read or set a camera's frame rate over ONVIF")
    p.add_argument("--rtsp", required=True, help="the camera's RTSP URL (login + address)")
    p.add_argument("--onvif-port", type=int, default=80)
    p.add_argument("--token", help="encoder config token to change (default: the "
                                   "smallest-resolution one, i.e. the substream)")
    p.add_argument("--set", type=int, metavar="FPS", help="new FrameRateLimit")
    p.add_argument("--bitrate", type=int, metavar="KBPS",
                   help="also set BitrateLimit (more frames in the same bitrate "
                        "means fewer bits per frame)")
    a = p.parse_args()

    u = urlparse(a.rtsp)
    cam = Onvif(u.hostname, u.username or "admin", u.password or "", a.onvif_port)
    try:
        cam.sync_clock()
        cam.find_media()
        cfgs = cam.encoder_configs()
        if not cfgs:
            print("no video encoder configurations returned")
            return 1
        for c in cfgs:
            print("  ", describe(c))
        if a.token:
            target = next((c for c in cfgs if c.get("token") == a.token), None)
            if target is None:
                print(f"no config with token {a.token}")
                return 1
        else:
            area = lambda c: (int(c.find("tt:Resolution/tt:Width", NS).text)
                              * int(c.find("tt:Resolution/tt:Height", NS).text))
            target = min(cfgs, key=area)
        rng = cam.fps_range(target.get("token"))
        print(f"target: {target.get('token')}  allowed fps: {rng}")
        if a.set is None:
            return 0
        if rng and not (rng[0] <= a.set <= rng[1]):
            print(f"{a.set} fps is outside what the camera allows {rng}; nothing changed")
            return 1
        target.find("tt:RateControl/tt:FrameRateLimit", NS).text = str(a.set)
        if a.bitrate:
            target.find("tt:RateControl/tt:BitrateLimit", NS).text = str(a.bitrate)
        cam.set_config(target)
        after = next(c for c in cam.encoder_configs() if c.get("token") == target.get("token"))
        print("after:", describe(after))
        ok = describe(after)["fps"] == str(a.set)
        print("OK" if ok else "camera did not keep the new frame rate")
        return 0 if ok else 1
    except AuthError as e:
        print(e)
        return 2
    except RuntimeError as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())

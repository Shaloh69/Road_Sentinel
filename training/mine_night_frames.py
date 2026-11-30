#!/usr/bin/env python3
"""
Mine labelled training frames from the cameras' own night recordings.

WHY
---
The deployed vehicle model scores real cars at night around 0.36-0.5 and boxes
fixed scenery (the barrier, tyres, a pole, gates, a house, the camera's clock
overlay) as vehicles — docs/TRAINING.md. Public datasets contain neither this
road nor these cameras at night. The 5-minute recordings the senders upload
(E:\\RoadSentinel\\media\\recordings) do.

HOW
---
`scan` replays each recording through the DEPLOYED tracker (TrafficDetector,
with its confirmation rule) at the camera's 15 fps and sorts every track:

  moving     confirmed by the tracker: seen, measured speed, really travelled
  static     never confirmed, alive >= 1 s, drifted <= STATIC_DRIFT px —
             a phantom OR a genuinely parked vehicle; a HUMAN decides which
  ambiguous  everything else (1-3 frame sightings, slow drifters); any frame
             containing one is never used, because it may hold an unlabelled
             real vehicle

and proposes:
  pos frames  contain a moving vehicle and nothing ambiguous; labels are the
              moving boxes (+ static ones a human marks as parked vehicles)
  neg frames  contain nothing moving or ambiguous (preferably a phantom
              firing); empty label = "this scene has no vehicle in it"

Frames with the recorder's burned-in boxes are skipped: training on them would
teach the model that a yellow rectangle means "vehicle".

NOTHING IS ACCEPTED AUTOMATICALLY. `scan` writes contact sheets to
OUT/review/. A human checks them and writes OUT/decisions.json; only then does
`build` write a YOLO dataset. An unlabelled real vehicle in a training image
teaches the model to miss vehicles — the dangerous direction.

    python mine_night_frames.py scan --out D:\\RoadSentinel\\datasets\\night_mined \\
        --weights <best.pt> --clips <rec1.mp4> <rec2.mp4> ...
    python mine_night_frames.py assist --out ... --weights <best.pt>
    # review OUT/review/*.jpg, write OUT/decisions.json (format in build())
    python mine_night_frames.py build --out D:\\RoadSentinel\\datasets\\night_mined \\
        --dataset D:\\RoadSentinel\\datasets\\processed\\busay_night --val-clips <uuid> ...
"""

import argparse
import collections
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "server" / "ai-service" / "app" / "models"))
from traffic_detector import TrafficDetector  # noqa: E402  (the deployed tracker)

CLASSES = ["car", "motorcycle", "bicycle", "bus", "truck"]   # data.yaml order
ANALYSE_FPS = 15
STATIC_MIN_SECS = 1.0
STATIC_DRIFT = 15.0       # px: the measured phantoms drift 4.5-6.4 px
NEG_PER_CLIP = 8
NEG_SPACING = 15.0        # s between negatives from one clip
POS_SPACING_FRAMES = 8    # don't take near-identical frames of one vehicle
PPM = 8.6


def has_overlay(frame) -> bool:
    """The recorder's box colour is BGR (0,200,255). Look for straight runs of
    it — a rectangle edge or a label background — not scattered orange street
    light pixels."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (18, 150, 150), (32, 255, 255))
    if cv2.countNonZero(mask) < 60:
        return False
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
    horiz = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
    vert = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return cv2.countNonZero(horiz) + cv2.countNonZero(vert) > 40


def frames_of(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps / ANALYSE_FPS))
    i = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i % step:
            continue
        if frame.shape[1] != 640:
            frame = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
        yield i, i / fps, frame
    cap.release()


def centre(b):
    return b["x"] + b["width"] / 2, b["y"] + b["height"] / 2


def scan(a):
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "review").mkdir(exist_ok=True)
    det = TrafficDetector(a.weights, device="cuda", confidence=a.conf)
    result = {"clips": [], "tracks": {}, "frames": []}
    sid = pid = nid = 0

    for clip in a.clips:
        clip = Path(clip)
        cid = clip.stem[:8]
        print(f"scan {clip.name}", flush=True)
        per_frame, tracks = {}, {}
        overlay = set()
        for idx, t, frame in frames_of(clip):
            if has_overlay(frame):
                overlay.add(idx)
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            dets = det.detect(buf.tobytes(), camera_id=cid, pixels_per_meter=PPM,
                              captured_at=1000.0 + t)
            per_frame[idx] = (t, dets)
            for d in dets:
                tr = tracks.setdefault(d["vehicle_id"], {"frames": [], "cls": collections.Counter(),
                                                         "c0": centre(d["bbox"]), "drift": 0.0,
                                                         "confirmed": False, "conf": 0.0})
                tr["frames"].append(idx); tr["t1"] = t; tr.setdefault("t0", t)
                tr["cls"][d["class"]] += 1
                tr["conf"] = max(tr["conf"], d["confidence"])
                cx, cy = centre(d["bbox"])
                tr["drift"] = max(tr["drift"], math.hypot(cx - tr["c0"][0], cy - tr["c0"][1]))
                tr["confirmed"] |= bool(d.get("confirmed"))
                tr.setdefault("crop_at", (idx, d["bbox"]))
                if len(tr["frames"]) == 4:
                    tr["crop_at"] = (idx, d["bbox"])

        def kind(tr):
            if tr["confirmed"]:
                return "moving"
            if tr["t1"] - tr["t0"] >= STATIC_MIN_SECS and tr["drift"] <= STATIC_DRIFT:
                return "static"
            return "ambiguous"

        keys = {}
        for vid, tr in tracks.items():
            k = kind(tr)
            if k == "static":
                key = f"S{sid}"; sid += 1
            elif k == "moving":
                key = f"T{len(result['tracks'])}"
            else:
                continue
            keys[vid] = key
            result["tracks"][key] = {"clip": cid, "kind": k, "cls": tr["cls"].most_common(1)[0][0],
                                     "conf": round(tr["conf"], 2), "life": round(tr["t1"] - tr["t0"], 1),
                                     "drift": round(tr["drift"], 1), "crop_at": tr["crop_at"]}

        def usable(idx):
            if idx in overlay:
                return None
            ds = per_frame[idx][1]
            ks = [keys.get(d["vehicle_id"]) for d in ds]
            if any(k is None for k in ks):
                return None           # an ambiguous detection is in the frame
            return ks

        # Positives: per moving track, frames near mid-life, spaced apart.
        chosen = {}
        for vid, tr in tracks.items():
            if keys.get(vid, "").startswith("T"):
                fr = tr["frames"]
                order = sorted(fr, key=lambda f: abs(f - fr[len(fr) // 2]))
                picks = []
                want = 2 if (tr["t1"] - tr["t0"]) > 3.0 else 1
                for f in order:
                    if len(picks) >= want:
                        break
                    if usable(f) is not None and all(abs(f - p) >= POS_SPACING_FRAMES for p in picks):
                        picks.append(f)
                for f in picks:
                    chosen[f] = "pos"
        # Negatives: no moving / ambiguous detections; phantom-firing first.
        neg_cands = [f for f in per_frame if f not in chosen
                     and (ks := usable(f)) is not None and all(k.startswith("S") for k in ks)]
        neg_cands.sort(key=lambda f: (-len(per_frame[f][1]), f))
        picked_t = []
        for f in neg_cands:
            t = per_frame[f][0]
            if len(picked_t) >= NEG_PER_CLIP:
                break
            if all(abs(t - u) >= NEG_SPACING for u in picked_t):
                picked_t.append(t)
                chosen[f] = "neg"

        # Second pass: save the chosen frames and track crops.
        crops_needed = {tr_["crop_at"][0]: k for k, tr_ in result["tracks"].items()
                        if tr_["clip"] == cid}
        for idx, t, frame in frames_of(clip):
            if idx in crops_needed:
                k = crops_needed[idx]
                b = result["tracks"][k]["crop_at"][1]
                x0, y0 = max(b["x"] - 40, 0), max(b["y"] - 40, 0)
                crop = frame[y0:b["y"] + b["height"] + 40, x0:b["x"] + b["width"] + 40].copy()
                cv2.rectangle(crop, (b["x"] - x0, b["y"] - y0),
                              (b["x"] - x0 + b["width"], b["y"] - y0 + b["height"]), (0, 255, 255), 1)
                cv2.imwrite(str(out / "frames" / f"crop_{k}.jpg"), crop)
            if idx not in chosen:
                continue
            k = chosen[idx]
            if k == "pos":
                fid = f"P{pid}"; pid += 1
            else:
                fid = f"N{nid}"; nid += 1
            name = f"{cid}_{idx:06d}.jpg"
            cv2.imwrite(str(out / "frames" / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            result["frames"].append({"id": fid, "file": name, "clip": cid, "kind": k, "dets": [
                {"key": keys[d["vehicle_id"]], "bbox": d["bbox"], "cls": d["class"],
                 "conf": d["confidence"]} for d in per_frame[idx][1]]})
        result["clips"].append({"clip": cid, "file": clip.name,
                                "frames_analysed": len(per_frame), "overlay_frames": len(overlay)})
        print(f"  {cid}: analysed {len(per_frame)}, overlay {len(overlay)}, "
              f"pos {sum(1 for v in chosen.values() if v == 'pos')}, "
              f"neg {sum(1 for v in chosen.values() if v == 'neg')}", flush=True)
        (out / "scan.json").write_text(json.dumps(result, indent=1))

    sheets(out, result)


def _tile(img, label, w, h, colour=(0, 255, 0)):
    sc = min(w / img.shape[1], (h - 22) / img.shape[0])
    im = cv2.resize(img, (max(1, int(img.shape[1] * sc)), max(1, int(img.shape[0] * sc))))
    t = np.zeros((h, w, 3), np.uint8)
    t[:im.shape[0], :im.shape[1]] = im
    cv2.putText(t, label, (3, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)
    return t


def _sheet(tiles, cols, path):
    w, h = tiles[0].shape[1], tiles[0].shape[0]
    rows = [np.hstack(tiles[i:i + cols] + [np.zeros((h, w, 3), np.uint8)] * (cols - len(tiles[i:i + cols])))
            for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def sheets(out: Path, result: dict) -> None:
    rv = out / "review"
    statics = [k for k, t in result["tracks"].items() if t["kind"] == "static"]
    tiles = []
    for k in statics:
        p = out / "frames" / f"crop_{k}.jpg"
        if p.exists():
            t = result["tracks"][k]
            tiles.append(_tile(cv2.imread(str(p)), f"{k} {t['cls']} {t['conf']} {t['life']}s", 200, 200))
    for n in range(0, len(tiles), 24):
        _sheet(tiles[n:n + 24], 6, rv / f"static_{n // 24:02d}.jpg")
    for kind, prefix in (("pos", "pos"), ("neg", "neg")):
        tiles = []
        for fr in [f for f in result["frames"] if f["kind"] == kind]:
            img = cv2.imread(str(out / "frames" / fr["file"]))
            for d in fr["dets"] + fr.get("extra", []):
                b = d["bbox"]
                col = {"T": (0, 255, 0), "S": (0, 0, 255), "X": (255, 0, 255)}[d["key"][0]]
                cv2.rectangle(img, (b["x"], b["y"]), (b["x"] + b["width"], b["y"] + b["height"]), col, 2)
                cv2.putText(img, f"{d['key']} {d['cls']}", (b["x"], max(12, b["y"] - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            tiles.append(_tile(img, fr["id"], 400, 322))
        for n in range(0, len(tiles), 12):
            _sheet(tiles[n:n + 12], 4, rv / f"{prefix}_{n // 12:02d}.jpg")
    tiles = []
    for fr in result["frames"]:
        if not fr.get("extra"):
            continue
        img = cv2.imread(str(out / "frames" / fr["file"]))
        for d in fr["extra"]:
            b = d["bbox"]
            x0, y0 = max(b["x"] - 30, 0), max(b["y"] - 30, 0)
            crop = img[y0:b["y"] + b["height"] + 30, x0:b["x"] + b["width"] + 30].copy()
            cv2.rectangle(crop, (b["x"] - x0, b["y"] - y0),
                          (b["x"] - x0 + b["width"], b["y"] - y0 + b["height"]), (255, 0, 255), 1)
            tiles.append(_tile(crop, f"{d['key']} {d['cls']} {d['conf']}", 160, 160, (255, 0, 255)))
    for n in range(0, len(tiles), 48):
        _sheet(tiles[n:n + 48], 8, rv / f"extra_{n // 48:02d}.jpg")
    print(f"review sheets in {rv}")


def _iou(a, b):
    ax2, ay2 = a["x"] + a["width"], a["y"] + a["height"]
    bx2, by2 = b["x"] + b["width"], b["y"] + b["height"]
    iw = max(0, min(ax2, bx2) - max(a["x"], b["x"]))
    ih = max(0, min(ay2, by2) - max(a["y"], b["y"]))
    inter = iw * ih
    union = a["width"] * a["height"] + b["width"] * b["height"] - inter
    return inter / union if union else 0.0


def assist(a):
    """Re-detect every candidate frame at a LOW confidence and record boxes the
    tracker did not report ("extra", ids X0..). Vehicles the model scores
    0.1-0.3 (far parked cars, dark cars) would otherwise go in unlabelled. A
    human marks which extras are vehicles; the rest are ignored."""
    from ultralytics import YOLO
    out = Path(a.out)
    res = json.loads((out / "scan.json").read_text())
    model = YOLO(a.weights)
    xid = 0
    for fr in res["frames"]:
        img = cv2.imread(str(out / "frames" / fr["file"]))
        r = model.predict(img, conf=a.conf, iou=0.45, agnostic_nms=True, verbose=False)[0]
        fr["extra"] = []
        for box in r.boxes:
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            b = {"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1}
            if any(_iou(b, d["bbox"]) > 0.3 for d in fr["dets"]):
                continue
            fr["extra"].append({"key": f"X{xid}", "bbox": b, "conf": round(float(box.conf[0]), 2),
                                "cls": model.names[int(box.cls[0])]})
            xid += 1
    (out / "scan.json").write_text(json.dumps(res, indent=1))
    print(f"extra low-confidence boxes: {xid}")
    sheets(out, res)


def build(a):
    """decisions.json:
        {"parked_vehicles": ["S3", ...],     static tracks that ARE vehicles (labelled)
         "drop_frames":     ["P5", "N7"],    frames not to use at all
         "not_vehicles":    ["T12", ...],    moving tracks that are not vehicles
                                             (pedestrians): left unlabelled
         "class_override":  {"T4": "car"},   wrong class on a moving/parked track
         "extra_vehicles":  {"X3": "car"}}   low-confidence extras that ARE vehicles
    """
    out, ds = Path(a.out), Path(a.dataset)
    res = json.loads((out / "scan.json").read_text())
    dec = json.loads((out / "decisions.json").read_text())
    parked, drop = set(dec.get("parked_vehicles", [])), set(dec.get("drop_frames", []))
    notveh, override = set(dec.get("not_vehicles", [])), dec.get("class_override", {})
    extra_veh = dec.get("extra_vehicles", {})        # {"X3": "car"}
    val = set(c[:8] for c in a.val_clips)
    counts = collections.Counter()
    for fr in res["frames"]:
        if fr["id"] in drop:
            counts["dropped"] += 1
            continue
        split = "valid" if fr["clip"] in val else "train"
        img = cv2.imread(str(out / "frames" / fr["file"]))
        h, w = img.shape[:2]
        lines = []
        for d in fr["dets"] + fr.get("extra", []):
            k = d["key"]
            if (k.startswith("T") and k not in notveh) or k in parked or k in extra_veh:
                cls = extra_veh.get(k) or override.get(k, res["tracks"].get(k, {}).get("cls"))
                b = d["bbox"]
                lines.append(f"{CLASSES.index(cls)} {(b['x'] + b['width'] / 2) / w:.6f} "
                             f"{(b['y'] + b['height'] / 2) / h:.6f} {b['width'] / w:.6f} {b['height'] / h:.6f}")
        stem = a.prefix + Path(fr["file"]).stem
        (ds / split / "images").mkdir(parents=True, exist_ok=True)
        (ds / split / "labels").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ds / split / "images" / (stem + ".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (ds / split / "labels" / (stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        counts[f"{split}_{'labelled' if lines else 'background'}"] += 1
        counts["boxes"] += len(lines)
    print(dict(counts))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--out", required=True)
    s.add_argument("--weights", required=True)
    s.add_argument("--conf", type=float, default=0.5)
    s.add_argument("--clips", nargs="+", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--dataset", required=True)
    b.add_argument("--val-clips", nargs="*", default=[])
    b.add_argument("--prefix", default="busay_night_",
                   help="image filename prefix (busay_day_ for daytime recordings)")
    x = sub.add_parser("assist")
    x.add_argument("--out", required=True)
    x.add_argument("--weights", required=True)
    x.add_argument("--conf", type=float, default=0.10)
    a = ap.parse_args()
    {"scan": scan, "build": build, "assist": assist}[a.cmd](a)


if __name__ == "__main__":
    main()

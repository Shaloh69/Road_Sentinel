#!/usr/bin/env python3
"""
Road Sentinel — label mined frames with a large "teacher" detector.

Why (2026-11-30): the deployed nano model misses vehicles that are close to
the camera and plainly visible — seen from the pole they are top-down, which
the training data barely has (the delivery motorcycle in the middle of Camera
A's road, a scooter and rider in full view). mine_night_frames.py can only
label what that same model already detects, so exactly those vehicles were
left out. A large COCO-pretrained model (yolo11x) finds them, and its boxes,
reviewed by eye, become the labels the small model is trained on. The
teacher in turn misses small far vehicles, so the tracker's confirmed boxes
are added where no teacher box covers them (marked * on the sheets).

    python teacher_label.py --frames D:\\RoadSentinel\\datasets\\day_mined\\frames \\
        --scan D:\\RoadSentinel\\datasets\\day_mined\\scan.json --out D:\\RoadSentinel\\datasets\\day_teacher

Writes labels/<frame>.txt (YOLO format, project classes) and review sheets,
6 frames per sheet with every box numbered, for the by-eye pass. Decisions go
in <out>/decisions.json: {"drop_frames": [...], "drop_boxes": {"<frame>": [i, ...]},
"class_override": {"<frame>:<i>": "car"}}; `build` then writes the dataset.

Class convention follows acquire_datasets.py: tricycles and scooters are
motorcycle, pickups and vans are truck. COCO has no tricycle class; the
teacher calls them motorcycle or car, so they are checked in review.
"""

import argparse
import json
from pathlib import Path

import cv2

CLASSES = ["car", "motorcycle", "bicycle", "bus", "truck"]          # data.yaml order
COCO = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
PERSON = 0
COLOURS = {"car": (0, 255, 0), "motorcycle": (255, 0, 255), "bicycle": (255, 255, 0),
           "bus": (0, 128, 255), "truck": (0, 255, 255)}


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def inside(a, b):
    """Fraction of box a's area that lies inside box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area > 0 else 0.0


def merge_riders(vehicles, persons):
    """Our labels box a two-wheeler WITH its rider (as the base dataset does);
    COCO boxes the machine and the person separately. Grow each two-wheeler
    box over a person standing on it: person centre inside it horizontally,
    person's lower half overlapping it."""
    for v in vehicles:
        if v["cls"] not in ("motorcycle", "bicycle"):
            continue
        x1, y1, x2, y2 = v["xyxy"]
        for p in persons:
            px1, py1, px2, py2 = p
            pcx = (px1 + px2) / 2
            if x1 <= pcx <= x2 and py2 > y1 and (py1 + py2) / 2 < y2:
                x1, y1, x2, y2 = min(x1, px1), min(y1, py1), max(x2, px2), max(y2, py2)
        v["xyxy"] = (x1, y1, x2, y2)
    return vehicles


def label(a):
    from ultralytics import YOLO
    out = Path(a.out)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    (out / "review").mkdir(exist_ok=True)
    scan = json.loads(Path(a.scan).read_text())
    frames = [f for f in scan["frames"]]
    parked, exclude = set(a.parked), set(a.exclude)
    model = YOLO(a.model)
    result = {}
    for fr in frames:
        path = Path(a.frames) / fr["file"]
        img = cv2.imread(str(path))
        if img is None:
            continue
        r = model.predict(img, imgsz=a.imgsz, conf=0.05, verbose=False)[0]
        vehicles, persons, faint = [], [], []
        for b in r.boxes:
            c = int(b.cls[0]); cf = float(b.conf[0])
            xyxy = tuple(float(v) for v in b.xyxy[0].tolist())
            if c == PERSON and cf >= 0.35:
                persons.append(xyxy)
            elif c in COCO and cf >= a.conf:
                vehicles.append({"cls": COCO[c], "conf": round(cf, 2), "xyxy": xyxy})
            elif c in COCO:
                faint.append(xyxy)        # too weak to label, enough to vouch
        vehicles = merge_riders(vehicles, persons)
        for v in vehicles:
            v["src"] = "t"
        # The teacher misses small, far vehicles that the tracker does catch.
        # Add the tracker's confirmed-moving (T) and reviewed-parked boxes
        # wherever no teacher box covers them.
        keys = [d.get("key", "") for d in fr.get("dets", [])]
        if any(k in exclude for k in keys):
            continue                  # an ambiguous static track is in view
        for d in fr.get("dets", []):
            k = d.get("key", "")
            if not (k.startswith("T") or k in parked):
                continue
            b = d["bbox"]
            xyxy = (b["x"], b["y"], b["x"] + b["width"], b["y"] + b["height"])
            # Review found tracker boxes on pedestrians and on parts of a
            # bike the teacher had already boxed whole. The teacher is good at
            # people: keep a tracker box if it sees any vehicle there, drop it
            # if it sees only a person there.
            if any(inside(xyxy, v["xyxy"]) >= 0.6 for v in vehicles):
                continue
            vouched = any(iou(xyxy, f) >= 0.3 for f in faint)
            if not vouched and any(iou(xyxy, p) >= 0.4 for p in persons):
                continue
            if all(iou(xyxy, v["xyxy"]) < 0.3 for v in vehicles):
                cls = scan["tracks"].get(k, {}).get("cls", "car")
                vehicles.append({"cls": cls, "conf": None, "xyxy": xyxy, "src": "k", "key": k})
        result[fr["id"]] = {"file": fr["file"], "clip": fr["clip"], "kind": fr["kind"],
                            "boxes": vehicles, "size": img.shape[1::-1]}
    (out / "teacher.json").write_text(json.dumps(result, indent=1))
    sheets(out, result, Path(a.frames))
    n = sum(len(v["boxes"]) for v in result.values())
    print(f"teacher boxes: {n} in {len(result)} frames; sheets in {out / 'review'}")


def sheets(out, result, frames_dir, per=6, tile_w=640):
    ids = list(result)
    for s in range(0, len(ids), per):
        tiles = []
        for fid in ids[s:s + per]:
            fr = result[fid]
            img = cv2.imread(str(frames_dir / fr["file"]))
            for i, v in enumerate(fr["boxes"]):
                x1, y1, x2, y2 = map(int, v["xyxy"])
                col = COLOURS[v["cls"]]
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
                tag = f"{i}{v['cls'][0]}{'' if v.get('src', 't') == 't' else '*'}"
                cv2.putText(img, tag, (x1 + 2, max(y1 + 16, 16)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
                cv2.putText(img, tag, (x1 + 2, max(y1 + 16, 16)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1)
            cv2.rectangle(img, (0, 0), (150, 30), (0, 0, 0), -1)
            cv2.putText(img, fid, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            tiles.append(cv2.resize(img, (tile_w, int(img.shape[0] * tile_w / img.shape[1]))))
        while len(tiles) < per:
            tiles.append(tiles[0] * 0)
        rows = [cv2.hconcat(tiles[i:i + 3]) for i in range(0, per, 3)]
        cv2.imwrite(str(out / "review" / f"t_{s // per:03d}.jpg"), cv2.vconcat(rows),
                    [cv2.IMWRITE_JPEG_QUALITY, 80])


def build(a):
    out = Path(a.out); ds = Path(a.dataset)
    result = json.loads((out / "teacher.json").read_text())
    dec = json.loads((out / "decisions.json").read_text()) if (out / "decisions.json").exists() else {}
    drop = set(dec.get("drop_frames", [])); dropb = dec.get("drop_boxes", {})
    over = dec.get("class_override", {})
    val = set(c[:8] for c in a.val_clips)
    counts = {}
    for fid, fr in result.items():
        if fid in drop:
            counts["dropped"] = counts.get("dropped", 0) + 1
            continue
        split = "valid" if fr["clip"] in val else "train"
        img = cv2.imread(str(Path(a.frames) / fr["file"]))
        h, w = img.shape[:2]
        lines = []
        for i, v in enumerate(fr["boxes"]):
            if i in dropb.get(fid, []):
                continue
            cls = over.get(f"{fid}:{i}", v["cls"])
            x1, y1, x2, y2 = v["xyxy"]
            lines.append(f"{CLASSES.index(cls)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        stem = a.prefix + Path(fr["file"]).stem
        for sub in ("images", "labels"):
            (ds / split / sub).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ds / split / "images" / (stem + ".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (ds / split / "labels" / (stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        k = f"{split}_{'labelled' if lines else 'background'}"
        counts[k] = counts.get(k, 0) + 1
        counts["boxes"] = counts.get("boxes", 0) + len(lines)
    print(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("label")
    l.add_argument("--frames", required=True); l.add_argument("--scan", required=True)
    l.add_argument("--out", required=True); l.add_argument("--model", default="yolo11x.pt")
    l.add_argument("--conf", type=float, default=0.25); l.add_argument("--imgsz", type=int, default=960)
    l.add_argument("--parked", nargs="*", default=[], help="static (S) keys reviewed as parked vehicles")
    l.add_argument("--exclude", nargs="*", default=[], help="static keys too ambiguous to label: drop their frames")
    b = sub.add_parser("build")
    b.add_argument("--out", required=True); b.add_argument("--frames", required=True)
    b.add_argument("--dataset", required=True); b.add_argument("--val-clips", nargs="*", default=[])
    b.add_argument("--prefix", default="busay_day_")
    a = ap.parse_args()
    label(a) if a.cmd == "label" else build(a)


if __name__ == "__main__":
    main()

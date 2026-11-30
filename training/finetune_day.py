"""Fine-tune on base data + reviewed Busay night frames + reviewed Busay DAY frames.

Starts from the night fine-tune (vehicle_yolo26n_night_20261129), which already
learned the night recordings. The day frames (2026-11-30, both cameras) were
labelled by a yolo11x teacher plus the tracker and reviewed by eye
(training/teacher_label.py, docs/TRAINING.md 2c): they add the close, top-down
vehicles the nano model missed in plain daylight, and the daytime phantoms
(tyres, a wall grille, the timestamp overlay, a fence shadow) as background.
"""
import shutil
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(r"D:\RoadSentinel\datasets\processed")
START_W = r"D:\RoadSentinel\models\runs\vehicle\vehicle_yolo26n_night_20261129\weights\best.pt"
OVERSAMPLE = {"busay_night": 4, "busay_day": 3}   # small sets, weighted up


def oversample(name, times):
    src, dst = ROOT / name, ROOT / f"{name}_x{times}"
    if dst.exists():
        shutil.rmtree(dst)
    for sub in ("images", "labels"):
        (dst / "train" / sub).mkdir(parents=True)
    for img in (src / "train" / "images").glob("*.jpg"):
        lab = src / "train" / "labels" / (img.stem + ".txt")
        for r in range(times):
            shutil.copy2(img, dst / "train" / "images" / f"{img.stem}_r{r}.jpg")
            shutil.copy2(lab, dst / "train" / "labels" / f"{img.stem}_r{r}.txt")
    return f"{dst.name}/train/images"


def main():
    extra = [oversample(n, t) for n, t in OVERSAMPLE.items()]
    yaml = ROOT / "busay_vehicle_plus_night_day.yaml"
    yaml.write_text(
        f"path: {ROOT.as_posix()}\n"
        "train:\n  - busay_vehicle_detection/train/images\n"
        + "".join(f"  - {e}\n" for e in extra)
        + "val:\n  - busay_vehicle_detection/valid/images\n"
        "  - busay_night/valid/images\n  - busay_day/valid/images\n"
        "nc: 5\nnames: [car, motorcycle, bicycle, bus, truck]\n")
    model = YOLO(START_W)
    model.train(data=str(yaml), epochs=30, imgsz=640, batch=16, workers=4,
                optimizer="SGD", lr0=0.002, lrf=0.1, momentum=0.937, warmup_epochs=1,
                patience=10, close_mosaic=5, seed=0,
                project=r"D:\RoadSentinel\models\runs\vehicle",
                name="vehicle_yolo26n_day_20261130", exist_ok=False)


if __name__ == "__main__":
    main()

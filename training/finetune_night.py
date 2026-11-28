"""Fine-tune the deployed vehicle model on base data + reviewed Busay night frames."""
import shutil
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(r"D:\RoadSentinel\datasets\processed")
NIGHT, OS = ROOT / "busay_night", ROOT / "busay_night_x4"
BASE_W = r"D:\RoadSentinel\models\runs\vehicle\vehicle_yolo26n_20260203_032528\weights\best.pt"

def oversample(times=4):
    if OS.exists():
        shutil.rmtree(OS)
    for sub in ("images", "labels"):
        (OS / "train" / sub).mkdir(parents=True)
    for img in (NIGHT / "train" / "images").glob("*.jpg"):
        lab = NIGHT / "train" / "labels" / (img.stem + ".txt")
        for r in range(times):
            shutil.copy2(img, OS / "train" / "images" / f"{img.stem}_r{r}.jpg")
            shutil.copy2(lab, OS / "train" / "labels" / f"{img.stem}_r{r}.txt")

def main():
    oversample()
    yaml = ROOT / "busay_vehicle_plus_night.yaml"
    yaml.write_text(
        f"path: {ROOT.as_posix()}\n"
        "train:\n  - busay_vehicle_detection/train/images\n  - busay_night_x4/train/images\n"
        "val:\n  - busay_vehicle_detection/valid/images\n  - busay_night/valid/images\n"
        "nc: 5\nnames: [car, motorcycle, bicycle, bus, truck]\n")
    model = YOLO(BASE_W)
    model.train(data=str(yaml), epochs=30, imgsz=640, batch=16, workers=4,
                optimizer="SGD", lr0=0.002, lrf=0.1, momentum=0.937, warmup_epochs=1,
                patience=10, close_mosaic=5, seed=0,
                project=r"D:\RoadSentinel\models\runs\vehicle",
                name="vehicle_yolo26n_night_20261129", exist_ok=False)

if __name__ == "__main__":
    main()

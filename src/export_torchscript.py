from pathlib import Path
from ultralytics import YOLO

SRC_DIR = Path(__file__).resolve().parent

model = YOLO(str(SRC_DIR / "yolo11n.pt"))

model.export(
    format="torchscript",
    imgsz=640,
    batch=1,
    nms=False
)

from pathlib import Path
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent

#image_path = PROJECT_ROOT / "images" / "test_image_001.jpg"
model_path = PROJECT_ROOT / "src" / "yolo11n.pt"

model = YOLO(str(model_path))

results = model.predict(
    source=str(PROJECT_ROOT / "images"),
    device="cpu",
    imgsz=640,
    rect=False,
    save=True
)


for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print(model.names[class_id], round(confidence, 3))

import os
import ultralytics
from ultralytics import YOLO

#base yolo -> slimmer vers
src_yaml = os.path.join(os.path.dirname(ultralytics.__file__), "cfg/models/26/yolo26.yaml")
with open(src_yaml) as f:
    yaml_txt = f.read()

yaml_txt = yaml_txt.replace("n: [0.50, 0.25, 1024]", "n: [0.33, 0.15, 512]")
with open("yolo26n_half.yaml", "w") as f:
    f.write(yaml_txt)

print("Created slimmed yolo26n_half.yaml")

#actual training
model = YOLO("yolo26n_half.yaml").load("yolo26n.pt")
model.train(
    data="voc2007.yaml",
    epochs=50,
    imgsz=416,
    name="modified_yolo26n_half"
)

print("Training complete! Weights saved to runs/detect/modified_yolo26n_half/weights/best.pt")


from ultralytics import YOLO

model = YOLO("yolo26n.pt")

model.train(data="VOC.yaml", epochs=50, imgsz=640)


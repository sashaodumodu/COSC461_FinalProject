import csv
from ultralytics import YOLO

baseline_weights = "runs/detect/train/weights/best.pt"
modified_weights = "runs/detect/modified_yolo26n_half/weights/best.pt"

configs = [
    ("Baseline_FP32_640", baseline_weights, 640, False),
    ("Modified_Fast_FP16_416", modified_weights, 416, True),
]


experiments = [
    ("Clean", "voc2007.yaml"),
    ("Pixelate", "voc_pixelate.yaml"),
    ("Blur", "voc_blur.yaml"),
    ("Crop", "voc_crop.yaml"),
    ("Contrast", "voc_contrast.yaml"),
]

results_rows = []

for model_name, weights_path, imgsz, use_half in configs:
    model = YOLO(weights_path)
    for exp_name, data_yaml in experiments:
        print(f"\n--- Evaluating {model_name} on {exp_name} ---")
        metrics = model.val(
            data=data_yaml,
            imgsz=imgsz,
            half=use_half,
            batch=1,
            name=f"eval_{model_name}_{exp_name}"
        )
        inf_ms = metrics.speed["inference"]
        fps = 1000.0 / inf_ms if inf_ms > 0 else 0.0

        results_rows.append({
            "Model": model_name,
            "Experiment": exp_name,
            "Precision": round(float(metrics.box.mp), 4),
            "Recall": round(float(metrics.box.mr), 4),
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50_95": round(float(metrics.box.map), 4),
            "Inference_ms": round(float(inf_ms), 2),
            "FPS": round(float(fps), 1),
        })

csv_file = "experiment_results.csv"
with open(csv_file, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results_rows[0].keys())
    writer.writeheader()
    writer.writerows(results_rows)

print(f"\nDone! Complete results saved to {csv_file}")


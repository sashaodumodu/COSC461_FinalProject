import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("experiment_results.csv")
print("\n=== Summary Table ===")
print(df.to_string(index=False))

experiments = ["Clean", "Pixelate", "Blur", "Crop", "Contrast"]
models = df["Model"].unique()

# mAP@50 across 5 experiments
x = np.arange(len(experiments))
width = 0.35 if len(models) == 2 else 0.25

fig, ax = plt.subplots(figsize=(10, 5))
for i, m in enumerate(models):
    sub = df[df["Model"] == m].set_index("Experiment").loc[experiments]
    offset = (i - (len(models) - 1) / 2) * width
    bars = ax.bar(x + offset, sub["mAP50"], width, label=m)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)

ax.set_ylabel("mAP@50")
ax.set_title("Baseline vs. Modified YOLO26n Across Perturbations")
ax.set_xticks(x)
ax.set_xticklabels(experiments)
ax.set_ylim(0, min(1.0, df["mAP50"].max() + 0.12))
ax.legend()
plt.tight_layout()
plt.savefig("accuracy_comparison.png", dpi=200)

# speed and fps comparisons
speed_summary = df.groupby("Model")[["Inference_ms", "FPS", "mAP50"]].mean().reset_index()
fig, ax1 = plt.subplots(figsize=(8, 4.5))
bars = ax1.bar(speed_summary["Model"], speed_summary["Inference_ms"], color=["#4C72B0", "#DD8452", "#55A868"][:len(models)], width=0.45)
ax1.bar_label(bars, fmt="%.2f ms", padding=4)
ax1.set_ylabel("Average Inference Latency (ms / image) [Lower = Faster]")
ax1.set_title("Inference Latency Comparison (RTX 5060Ti, batch=1)")
ax1.set_ylim(0, speed_summary["Inference_ms"].max() * 1.25)
plt.tight_layout()
plt.savefig("speed_comparison.png", dpi=200)

print("\nSaved accuracy_comparison.png and speed_comparison.png!")


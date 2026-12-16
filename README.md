# COSC461_FinalProject

## Introduction
This project evaluates how different model configurations and image quality conditions affect the accuracy and robustness of YOLO26n, a lightweight object detection model. Using the PASCAL-C 2007 dataset, which contains annotated images across 20 object categories, we compare a baseline model (640-pixel resolution, FP32 precision) against a modified model (416-pixel resolution, FP16 precision). Images are evaluated under four visual transformations: pixelation, blur, cropping, and contrast adjustments, to examine how different conditions impact detection performance. Through these comparisons, the project aims to understand the tradeoffs between detection accuracy, robustness, and computational efficiency. 

## Model Comparison
| Parameter | Baseline | Modified | Change |
| -------- | -------- | -------- |---------|
| Architecture | yolo26.yaml | yolo26n_half.yaml | Smaller variant
| Scaling | [0.50, 0.25, 1024] | [0.33, 0.15, 512] | Smaller scale
| Weight | Entire pretrained model | Halved version | Only loads compatible layers from pt version
| Dataset | voc2007.yaml | voc2007.yaml | Constant
| Epochs | 50 | 50 | Constant
| Resolution | 640x640 | 416x416 | 58% less pixels
| FP Precision | 32-bit | 16-bit | Halved weight size 

## Experimental Design
Both models were evaluated under five different image conditions using the PASCAL VOC 2007 test dataset. The image transformations were implemented using OpenCV.
| Experiment | Description |
| --- | --- |
| Clean | Original images without transformations |
| Pixelation | 4x downsampling followed by nearest-neighbor upsampling |
| Blur | 9x9 Gaussian blur kernel |
| Cropping | Random 80% width and height crop with adjusted bounding boxes |
| Color Contrast | Reduced contrast using alpha=0.5 and beta=20 |

A total of ten evaluation runs were conducted. Precision, recall, mAP@50, mAP@50–95, inference latency, and FPS were recorded to compare the performance and speed of both models.

## Results and Discussion

Comparison of speeds, in Average Inference Latency, for the two YOLO26n models: 
| Model | Average Inference Latency (ms/image) |
| --- | --- |
| Baseline | 2.96 ms |
| Modified | 3.36 ms|

Performance of the Baseline vs Modified models across the 5 alteration experiments, in Mean Average Precision (mAP@50, mAP@50-95):
| Experiment | Baseline_FP32_640 (mAP@50) | Modified_Fast_FP16_416 (mAP@50) | 
| --- | --- | --- |
| Clean | 0.795 | 0.251 |
| Pixelation | 0.040 | 0.110 |
| Blur | 0.648 | 0.162 |
| Cropping | 0.764 | 0.242 |
| Color Contrast | 0.781 | 0.222 |

To summarize, in our experiments with YOLO26n, the baseline model vastly outperformed the modified model overall. The baseline performed approximately 13.5% faster, with far greater precision across four experiments (clean, blur, cropping, contrast). Notably, only in one experiment (pixelation) did the modified variation outperform the baseline. In our findings, the efficiency, reliability, and detection accuracy of YOLO26n diminished as more image alterations and model configurations were made. Overall, we determined that changes in model accuracy primarily decreased the image detection capabilities and robustness of the YOLO26n object detection model.


## Device Specifications
All experiments were done on a personal machine with the following hardware:
| OS | CPU | GPU | RAM |
|- |- |- |- | 
| Ubuntu 24.04 LTS | Intel Core Ultra 7 | NVIDIA GeForce RTX 5060Ti (16GB VRAM) | 32 GB DDR5 | 


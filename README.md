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
Text goes here.

## Device Specifications
All experiments were done on a personal machine with the following hardware:
| OS | CPU | GPU | RAM |
|- |- |- |- | 
| Ubuntu 24.04 LTS | Intel Core Ultra 7 | NVIDIA GeForce RTX 5060Ti (16GB VRAM) | 32 GB DDR5 | 


# COSC461_FinalProject

## Introduction
Text goes here. 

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
Text goes here.

## Results and Discussion
Text goes here.

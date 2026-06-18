# AgeVision AI 🧬

A Deep Learning project for Human Age Group Classification using Transfer Learning with MobileNetV2 and PyTorch.


## Project Description
This system predicts the age group of a person from a facial image.

The model uses Transfer Learning based on MobileNetV2 and classifies images into six age groups:
- Baby
- Child
- Teen
- Adult
- Middle-Age
- Senior

## Technologies Used
- Python
- PyTorch
- TorchVision
- MobileNetV2
- Flask
- HTML/CSS

## Dataset
UTKFace Age Dataset, from Kaggle

## Features
- Upload image through web interface
- Automatic image preprocessing
- Age group prediction
- Confidence score display
- Probability visualization for all classes

## Model
Base Model:
MobileNetV2 (Pretrained on ImageNet)

Technique:
Transfer Learning


## Run
Install dependencies:
```bash
pip install -r requirements.txt
```
Start server:
```bash
python server.py
```
Open:
```text
http://localhost:5000
```


## Author
Aiham Qaid
Mechatronics Engineering Student
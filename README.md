# Face Mask Detection System

## Overview

Face Mask Detection System is a real-time computer vision project that detects whether a person is wearing a face mask using a Convolutional Neural Network (CNN) and OpenCV. The system uses a webcam feed to detect faces, classify them as **Mask** or **No Mask**, and provide real-time monitoring.

## Features

* Real-time face detection using OpenCV Haar Cascade
* Face mask classification using a trained CNN model
* Live webcam monitoring
* Violation detection for individuals not wearing masks
* Automatic screenshot capture of violations
* CSV-based violation logging
* Audio alert system
* Real-time mask/no-mask counters

## Tech Stack

* Python
* TensorFlow / Keras
* OpenCV
* NumPy
* Scikit-Learn
* Pillow



## How It Works

1. Webcam captures live video frames.
2. OpenCV detects faces in each frame.
3. The detected face is resized and preprocessed.
4. The trained CNN predicts whether a mask is present.
5. Results are displayed in real time.
6. No-mask violations trigger:

   * Audio alert
   * Screenshot capture
   * CSV logging

## Installation

### Clone Repository

```bash
git clone https://github.com/manas2385/Face-Mask-Detection.git
cd Face-Mask-Detection
```

### Create Virtual Environment

```bash
python -m venv .venv
```

### Activate Environment

Windows:

```bash
.venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python app/detect.py
```

## Sample Output

* Green Bounding Box → Mask Detected
* Red Bounding Box → No Mask Detected
* Automatic violation logging and screenshot storage

## Future Improvements

* MobileNetV2 Transfer Learning
* Higher accuracy mask detection
* Multi-person monitoring
* Web dashboard for analytics
* Cloud-based violation storage
* Email/SMS alerts

## Learning Outcomes

This project demonstrates:

* Image preprocessing
* Deep learning using CNNs
* Real-time computer vision
* Model deployment
* Logging and monitoring systems
* OpenCV integration with TensorFlow


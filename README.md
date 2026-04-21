# AI-CAM: Parcel Waybill Detection System
Senior Thesis Project | Software Development

## Project Overview
An automated delivery verification system that uses Computer Vision to detect and capture high-confidence images of parcel waybills. This project aims to streamline the parcel receiving process via AI-driven object detection.

## Technical Stack
* **Model:** YOLOv8m (Fine-tuned on 1,100+ custom labeled images)
* **Training Hardware:** NVIDIA GeForce RTX 3050 GPU
* **Deployment Target:** Raspberry Pi 4
* **Languages:** Python, PHP (Laravel/Livewire for mobile integration)

## Training Results
The model was trained for 50 epochs with a batch size of 8.
* **Final Model:** `runs/detect/train2/weights/best.pt`
* **Accuracy (mAP50):** 0.92 (as seen in recent test runs)

## How to Test
1. Clone the repository.
2. Install dependencies: `pip install ultralytics opencv-python`
3. Run the live test: `python test_parcel_camera.py`
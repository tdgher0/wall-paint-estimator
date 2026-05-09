# Intelligent Wall Paint Estimation using Deep Learning and Computer Vision

An intelligent computer vision pipeline for automatic wall paint area estimation, real-world scaling, paint quantity prediction, and cost estimation using Deep Learning, Computer Vision, OCR, and AI-based scene understanding.

---

# Project Overview

An intelligent AI-powered wall paint estimation system that automatically detects paintable wall regions from indoor scene images and estimates real-world wall area, paint quantity, and painting cost using Deep Learning and Computer Vision techniques.

This project estimates the paintable wall area from a single indoor image using advanced AI and Computer Vision techniques.

The system performs:

* Wall segmentation using U-Net
* Depth estimation using MiDaS
* Object detection using YOLOv8
* OCR-based A4 paper detection for real-world scaling
* Paintable area extraction
* Real-world area estimation
* Paint quantity estimation
* Cost estimation

The project is designed as an end-to-end intelligent pipeline for smart interior paint estimation.

---

# Features

## Computer Vision Pipeline

* Semantic wall segmentation
* Indoor scene understanding
* Depth estimation
* Furniture/object removal
* Paintable region extraction

## Real-World Scaling

* OCR-based A4 paper detection
* Pixel-to-centimeter conversion
* Real-world wall area estimation

## Cost Estimation

* Paint quantity prediction
* Primer estimation
* Putty estimation
* Labour cost estimation
* Multi-tier paint pricing

## AI Models Used

* U-Net (Wall Segmentation)
* MiDaS (Depth Estimation)
* YOLOv8 (Object Detection)
* EasyOCR (Reference Detection)

---

# System Architecture

![System Architecture](system_architecture.png)

## Pipeline Flow

```text
Input Indoor Image
        ↓
Wall Segmentation (U-Net)
        ↓
Depth Estimation (MiDaS)
        ↓
Object Detection (YOLOv8)
        ↓
Paintable Area Extraction
        ↓
OCR-Based A4 Detection
        ↓
Pixel-to-Real-World Scaling
        ↓
Real-World Area Estimation
        ↓
Paint Quantity Estimation
        ↓
Cost Estimation
```

---

# Technologies Used

| Technology | Purpose                 |
| ---------- | ----------------------- |
| Python     | Core Development        |
| PyTorch    | Deep Learning Framework |
| OpenCV     | Image Processing        |
| U-Net      | Wall Segmentation       |
| MiDaS      | Depth Estimation        |
| YOLOv8     | Object Detection        |
| EasyOCR    | OCR Detection           |
| NumPy      | Numerical Computation   |
| Matplotlib | Visualization           |
| Git/GitHub | Version Control         |

---

# Dataset Used

## ADE20K

Used for:

* Wall segmentation
* Semantic scene understanding

## NYU Depth V2

Used for:

* Indoor depth estimation
* Scene geometry understanding

## COCO Dataset

Used indirectly through:

* YOLOv8 pretrained object detection

---

# Project Structure

```text
wall-paint-estimator/
│
├── checkpoints/
├── configs/
├── datasets/
├── demo_images/
├── estimation/
├── evaluation/
├── frontend/
├── inference/
├── outputs/
├── training/
├── utils/
│
├── main.py
├── requirements.txt
└── README.md
```

---

# Installation

## Clone Repository

```bash
git clone https://github.com/tdgher0/wall-paint-estimator.git
cd wall-paint-estimator
```

## Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux/Mac

```bash
python3 -m venv venv
source venv/bin/activate
```

---

# Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Download YOLOv8 Weights

```bash
pip install ultralytics
```

YOLO weights will automatically download during first execution.

---

# Run Complete Pipeline

```bash
python main.py
```

---

# Output Results

Generated outputs are saved in:

```text
outputs/results/
```

Outputs include:

* Wall mask
* Depth map
* Object mask
* Paintable mask
* Final overlay visualization
* Area estimation JSON
* Cost estimation JSON

---

# Sample Outputs

## Wall Segmentation

* Binary wall extraction
* Semantic indoor understanding

## Depth Estimation

* Per-pixel scene depth
* Indoor geometry understanding

## Paintable Area Extraction

* Furniture/object removal
* Clean wall region extraction

## Real-World Area Estimation

* OCR-based scaling
* Pixel-to-real-world conversion

## Cost Estimation

* Paint quantity prediction
* Material cost calculation
* Labour estimation

---

# Evaluation Metrics

The system is evaluated using:

| Metric         | Purpose               |
| -------------- | --------------------- |
| IoU            | Segmentation Accuracy |
| Dice Score     | Mask Similarity       |
| MAE            | Area Estimation Error |
| RMSE           | Estimation Stability  |
| Inference Time | Runtime Performance   |

---

# Example Results

| Parameter      | Value       |
| -------------- | ----------- |
| Estimated Area | 76.14 sq.ft |
| Paint Required | 1.52 litres |
| Estimated Cost | ₹2301.97    |

---

# Key Contributions

* AI-driven wall segmentation pipeline
* Real-world scaling using OCR
* Paintable area estimation from single image
* Integrated cost estimation system
* Modular deep learning architecture
* Complete end-to-end automation

---

# Future Scope

* Mobile application integration
* Streamlit/Flask web deployment
* Real-time video estimation
* 3D room reconstruction
* Multi-wall estimation
* Improved reference object detection
* Advanced material recommendation engine

---

# Limitations

* Requires visible reference object (A4 paper)
* Indoor scenes only
* Performance depends on lighting conditions
* Highly cluttered rooms may reduce segmentation quality

---

# Research Domains

* Computer Vision
* Artificial Intelligence
* Deep Learning
* Semantic Segmentation
* Scene Understanding
* OCR-Based Scaling
* Smart Interior Analytics

---

# Author

Tanmay Ghodke

Computer Engineering

Final Year Project

---

# License

This project is developed for academic and research purposes.

---

# Acknowledgements

* ADE20K Dataset
* NYU Depth V2 Dataset
* Ultralytics YOLOv8
* Intel MiDaS
* PyTorch
* OpenCV
* EasyOCR

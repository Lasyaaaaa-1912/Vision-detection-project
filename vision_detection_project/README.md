# Computer Vision: CNN vs Transformer Object Detection Comparison

**A comprehensive comparison of CNN-based (YOLOv5) and Transformer-based (DETR) object detection models on Pascal VOC 2012 dataset.**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Quick Start](#quick-start)
- [Training](#training)
- [Evaluation](#evaluation)
- [Results](#results)
- [Project Structure](#project-structure)
- [Key Findings](#key-findings)

---

## 🎯 Overview

This project implements and compares two state-of-the-art object detection paradigms:
- **CNN-based**: YOLOv5 (Anchor-based detection)
- **Transformer-based**: DETR (Set-based detection with transformers)

The comparison focuses on:
- **Accuracy**: mAP@0.5 and mAP@0.5:0.95
- **Data Efficiency**: Performance with 100%, 50%, 25%, and 10% of training data
- **Speed**: Inference time (FPS)
- **Stability**: Prediction consistency across multiple runs

---

## ✨ Features

- ✅ **Production-ready code** with comprehensive documentation
- ✅ **Complete data pipeline** for Pascal VOC 2012
- ✅ **YOLOv5 implementation** with pretrained weights
- ✅ **DETR implementation** with pretrained weights
- ✅ **Limited-data experiments** (100%, 50%, 25%, 10%)
- ✅ **Comprehensive metrics**: mAP, AP, Precision, Recall, F1
- ✅ **Visualization suite**: Training curves, PR curves, confusion matrices
- ✅ **Inference stability testing**
- ✅ **Jupyter notebooks** for interactive analysis
- ✅ **TensorBoard integration**

---

## 🔧 Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (recommended: 8GB+ VRAM)
- 20GB free disk space

### Setup

1. **Clone/Navigate to the project**:
```bash
cd C:\Users\lasya\.gemini\antigravity\scratch\vision_detection_project
```

2. **Create virtual environment**:
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

3. **Install dependencies**:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

4. **Verify installation**:
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

---

## 📦 Dataset Setup

### Pascal VOC 2012

**⚠️ IMPORTANT**: Update dataset paths in configuration files before running.

1. **Verify your VOC2012 dataset structure**:
```
/VOC2012_train_val/
├── Annotations/       # XML annotation files
├── ImageSets/
│   └── Main/
│       ├── train.txt
│       └── val.txt
├── JPEGImages/        # Image files
└── SegmentationClass/

/VOC2012_test/
├── JPEGImages/
└── ...
```

2. **Update configuration files** with correct paths:
   - `configs/yolov5_voc.yaml`
   - `configs/detr_voc.yaml`
   - Replace `/VOC2012_train_val/` with your actual path (e.g., `C:/Data/VOC2012_train_val/`)

---

## 🚀 Quick Start

### Test Data Pipeline
```bash
python data/dataset.py
```

### Test Metrics
```bash
python evaluation/metrics.py
```

### Generate Example Visualizations
```bash
python utils/visualization.py
```

---

## 🏋️ Training

### YOLOv5 Training

**Full dataset (100%)**:
```bash
python training/train_cnn.py \
    --config configs/yolov5_voc.yaml \
    --data-percent 1.0 \
    --epochs 100 \
    --save-dir results/checkpoints/yolov5_100pct
```

**Limited data (50%)**:
```bash
python training/train_cnn.py \
    --config configs/yolov5_voc.yaml \
    --data-percent 0.5 \
    --epochs 100 \
    --save-dir results/checkpoints/yolov5_50pct
```

### DETR Training

**Full dataset (100%)**:
```bash
python training/train_vit.py \
    --config configs/detr_voc.yaml \
    --data-percent 1.0 \
    --epochs 150 \
    --save-dir results/checkpoints/detr_100pct
```

### Run All Experiments
```bash
python experiments/limited_data.py --config configs/experiment_configs.yaml
```

---

## 📊 Evaluation

### Evaluate Trained Model
```bash
python evaluation/evaluate.py \
    --model yolov5 \
    --checkpoint results/checkpoints/yolov5_100pct/best.pt \
    --data-path /VOC2012_train_val \
    --save-dir results/evaluation/yolov5
```

### Compare Models
```bash
python experiments/compare_models.py \
    --yolov5-checkpoint results/checkpoints/yolov5_100pct/best.pt \
    --detr-checkpoint results/checkpoints/detr_100pct/best.pt \
    --save-dir results/comparison
```

### Stability Testing
```bash
python evaluation/stability_test.py \
    --checkpoint results/checkpoints/yolov5_100pct/best.pt \
    --num-runs 10
```

---

## 📈 Results

### Performance Summary

> **Note**: Results will be updated after training completion.

| Model | Data % | mAP@0.5 | mAP@0.5:0.95 | FPS | Params |
|-------|--------|---------|--------------|------|--------|
| YOLOv5 | 100% | TBD | TBD | TBD | 7.2M |
| YOLOv5 | 50% | TBD | TBD | TBD | 7.2M |
| YOLOv5 | 25% | TBD | TBD | TBD | 7.2M |
| YOLOv5 | 10% | TBD | TBD | TBD | 7.2M |
| DETR | 100% | TBD | TBD | TBD | 41M |
| DETR | 50% | TBD | TBD | TBD | 41M |
| DETR | 25% | TBD | TBD | TBD | 41M |
| DETR | 10% | TBD | TBD | TBD | 41M |

### Visualization Examples

Training curves, PR curves, and comparative plots will be saved in `results/plots/`.

---

## 📁 Project Structure

```
vision_detection_project/
├── configs/                  # Configuration files
│   ├── yolov5_voc.yaml
│   ├── detr_voc.yaml
│   └── experiment_configs.yaml
├── data/                     # Data processing
│   ├── voc_parser.py        # VOC XML parser
│   ├── dataset.py           # PyTorch datasets
│   └── augmentation.py      # Data augmentation
├── models/                   # Model implementations
│   ├── yolov5_detector.py   # YOLOv5 wrapper
│   ├── vit_detector.py      # DETR wrapper
│   └── model_utils.py       # Model utilities
├── training/                 # Training scripts
│   ├── trainer.py           # Base trainer
│   ├── train_cnn.py         # YOLOv5 training
│   └── train_vit.py         # DETR training
├── evaluation/               # Evaluation framework
│   ├── metrics.py           # mAP, IoU, etc.
│   ├── evaluate.py          # Evaluation pipeline
│   └── stability_test.py    # Stability testing
├── experiments/              # Experiment scripts
│   ├── limited_data.py      # Limited-data experiments
│   └── compare_models.py    # Model comparison
├── utils/                    # Utilities
│   ├── config.py            # Config management
│   ├── logger.py            # Logging utilities
│   └── visualization.py     # Plotting functions
├── notebooks/                # Jupyter notebooks
│   ├── exploratory_analysis.ipynb
│   ├── results_visualization.ipynb
│   ├── comparative_analysis.ipynb
│   └── inference_demo.ipynb
├── results/                  # Results directory
│   ├── checkpoints/         # Model checkpoints
│   ├── logs/                # Training logs
│   └── plots/               # Visualizations
├── tests/                    # Unit tests
├── requirements.txt          # Dependencies
└── README.md                # This file
```

---

## 🔍 Key Findings

> **Note**: Findings will be documented after completing experiments.

### Expected Insights:
1. **Data Efficiency**: How do CNNs vs Transformers perform with limited data?
2. **Speed vs Accuracy**: Trade-offs between inference speed and accuracy
3. **Architecture Impact**: How do inductive biases affect performance?
4. **Stability**: Which architecture produces more consistent predictions?

---

## 🙏 Acknowledgments

- [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5)
- [DETR](https://github.com/facebookresearch/detr) by Facebook AI
- [Pascal VOC Dataset](http://host.robots.ox.ac.uk/pascal/VOC/)
- [PyTorch](https://pytorch.org/)
- [Albumentations](https://github.com/albumentations-team/albumentations)

---

## 📝 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

Created as a comprehensive college final project for computer vision.

---

## ⭐ Next Steps

After completing training:
1. Update results table with actual metrics
2. Generate all visualization plots
3. Complete comparative analysis in notebooks
4. Document key findings
5. (Optional) Deploy web demo with Gradio/Streamlit

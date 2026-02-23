"""
Visualization utilities for object detection.

Provides functions for plotting training curves, PR curves, confusion matrices,
sample predictions, and comparative analysis.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import cv2
import torch
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import pandas as pd

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


# VOC class names
VOC_CLASSES = [
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
    'bus', 'car', 'cat', 'chair', 'cow',
    'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
]

# Colors for bounding boxes (BGR format)
COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
    (0, 255, 255), (128, 0, 0), (0, 128, 0), (0, 0, 128), (128, 128, 0),
    (128, 0, 128), (0, 128, 128), (255, 128, 0), (255, 0, 128), (128, 255, 0),
    (0, 255, 128), (128, 0, 255), (0, 128, 255), (192, 192, 192), (128, 128, 128)
]


def plot_training_curves(
    train_losses: List[float],
    val_losses: Optional[List[float]] = None,
    train_map: Optional[List[float]] = None,
    val_map: Optional[List[float]] = None,
    save_path: Optional[str] = None
):
    """
    Plot training curves (loss and mAP).
    
    Args:
        train_losses: Training losses per epoch
        val_losses: Validation losses per epoch (optional)
        train_map: Training mAP scores per epoch (optional)
        val_map: Validation mAP scores per epoch (optional)
        save_path: Path to save figure (optional)
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    epochs = range(1, len(train_losses) + 1)
    
    # Plot loss
    axes[0].plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    if val_losses is not None:
        axes[0].plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot mAP
    if train_map is not None or val_map is not None:
        if train_map is not None:
            axes[1].plot(epochs[:len(train_map)], train_map, 'b-', label='Train mAP', linewidth=2)
        if val_map is not None:
            axes[1].plot(epochs[:len(val_map)], val_map, 'r-', label='Val mAP', linewidth=2)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('mAP@0.5')
        axes[1].set_title('Mean Average Precision')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved training curves to {save_path}")
    
    plt.close()


def plot_pr_curve(
    precisions: np.ndarray,
    recalls: np.ndarray,
    ap: float,
    class_name: str = "",
    save_path: Optional[str] = None
):
    """
    Plot Precision-Recall curve.
    
    Args:
        precisions: Precision values
        recalls: Recall values
        ap: Average Precision
        class_name: Name of the class
        save_path: Path to save figure (optional)
    """
    plt.figure(figsize=(10, 8))
    plt.plot(recalls, precisions, 'b-', linewidth=2)
    plt.fill_between(recalls, precisions, alpha=0.2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve{" - " + class_name if class_name else ""}\nAP = {ap:.4f}')
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1.05])
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved PR curve to {save_path}")
    
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    normalize: bool = False,
    save_path: Optional[str] = None
):
    """
    Plot confusion matrix.
    
    Args:
        cm: Confusion matrix
        class_names: List of class names
        normalize: Whether to normalize the confusion matrix
        save_path: Path to save figure (optional)
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(16, 14))
    sns.heatmap(
        cm,
        annot=True,
        fmt='.2f' if normalize else 'd',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Normalized Count' if normalize else 'Count'}
    )
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix' + (' (Normalized)' if normalize else ''))
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved confusion matrix to {save_path}")
    
    plt.close()


def draw_boxes(
    image: np.ndarray,
    boxes: np.ndarray,
    labels: np.ndarray,
    scores: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
    thickness: int = 2
) -> np.ndarray:
    """
    Draw bounding boxes on image.
    
    Args:
        image: Input image (RGB or BGR)
        boxes: Bounding boxes in [xmin, ymin, xmax, ymax] format
        labels: Class labels
        scores: Confidence scores (optional)
        class_names: List of class names (optional)
        thickness: Box thickness
        
    Returns:
        Image with drawn boxes
    """
    image = image.copy()
    class_names = class_names or VOC_CLASSES
    
    for i, (box, label) in enumerate(zip(boxes, labels)):
        x1, y1, x2, y2 = map(int, box)
        color = COLORS[int(label) % len(COLORS)]
        
        # Draw box
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        
        # Draw label
        label_text = class_names[int(label)]
        if scores is not None:
            label_text += f" {scores[i]:.2f}"
        
        # Get text size for background
        (text_width, text_height), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        
        # Draw background rectangle for text
        cv2.rectangle(
            image,
            (x1, y1 - text_height - baseline - 5),
            (x1 + text_width, y1),
            color,
            -1
        )
        
        # Draw text
        cv2.putText(
            image,
            label_text,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
    
    return image


def plot_comparison_bars(
    data: Dict[str, Dict[str, float]],
    metric_name: str = "mAP@0.5",
    save_path: Optional[str] = None
):
    """
    Plot comparison bar chart for different models/scenarios.
    
    Args:
        data: Dictionary of {model_name: {scenario: value}}
        metric_name: Name of the metric being compared
        save_path: Path to save figure (optional)
    """
    df = pd.DataFrame(data).T
    
    fig, ax = plt.subplots(figsize=(12, 6))
    df.plot(kind='bar', ax=ax, width=0.8)
    ax.set_ylabel(metric_name)
    ax.set_title(f'{metric_name} Comparison')
    ax.legend(title='Data Scenario')
    ax.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved comparison plot to {save_path}")
    
    plt.close()


def plot_data_efficiency(
    data: Dict[str, Dict[float, float]],
    save_path: Optional[str] = None
):
    """
    Plot data efficiency curves (performance vs data percentage).
    
    Args:
        data: Dictionary of {model_name: {data_pct: mAP}}
        save_path: Path to save figure (optional)
    """
    plt.figure(figsize=(10, 6))
    
    for model_name, results in data.items():
        data_pcts = sorted(results.keys())
        maps = [results[pct] for pct in data_pcts]
        plt.plot(data_pcts, maps, marker='o', linewidth=2, markersize=8, label=model_name)
    
    plt.xlabel('Training Data Percentage (%)')
    plt.ylabel('mAP@0.5')
    plt.title('Data Efficiency: Performance vs Training Data Size')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 105])
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved data efficiency plot to {save_path}")
    
    plt.close()


def plot_per_class_ap(
    ap_scores: Dict[str, np.ndarray],
    class_names: List[str],
    save_path: Optional[str] = None
):
    """
    Plot per-class AP comparison as heatmap.
    
    Args:
        ap_scores: Dictionary of {model_name: ap_array}
        class_names: List of class names
        save_path: Path to save figure (optional)
    """
    # Create DataFrame
    df = pd.DataFrame(ap_scores, index=class_names)
    
    plt.figure(figsize=(10, 12))
    sns.heatmap(
        df,
        annot=True,
        fmt='.3f',
        cmap='RdYlGn',
        vmin=0,
        vmax=1,
        cbar_kws={'label': 'AP@0.5'}
    )
    plt.title('Per-Class Average Precision Comparison')
    plt.ylabel('Class')
    plt.xlabel('Model')
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved per-class AP heatmap to {save_path}")
    
    plt.close()


if __name__ == "__main__":
    # Example usage
    # Training curves
    epochs = 50
    train_loss = [1.0 - i * 0.01 for i in range(epochs)]
    val_loss = [1.0 - i * 0.009 + np.random.normal(0, 0.02) for i in range(epochs)]
    train_map = [i * 0.01 for i in range(epochs)]
    val_map = [i * 0.009 + np.random.normal(0, 0.01) for i in range(epochs)]
    
    plot_training_curves(
        train_loss,
        val_loss,
        train_map,
        val_map,
        save_path="results/plots/training_curves_example.png"
    )
    
    print("Generated example plots")

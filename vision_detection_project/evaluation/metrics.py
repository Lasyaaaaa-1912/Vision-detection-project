"""
Evaluation metrics for object detection.

Implements mAP, AP, IoU, Precision-Recall curves, and other metrics.
"""

import numpy as np
import torch
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Compute IoU between two boxes.
    
    Args:
        box1: Box in [xmin, ymin, xmax, ymax] format
        box2: Box in [xmin, ymin, xmax, ymax] format
        
    Returns:
        IoU score
    """
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    # Intersection area
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
        return 0.0
    
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    
    # Union area
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0


def compute_iou_batch(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """
    Compute IoU between two sets of boxes (vectorized).
    
    Args:
        boxes1: Array of shape (N, 4) in [xmin, ymin, xmax, ymax] format
        boxes2: Array of shape (M, 4) in [xmin, ymin, xmax, ymax] format
        
    Returns:
        IoU matrix of shape (N, M)
    """
    # Expand dimensions for broadcasting
    boxes1 = np.expand_dims(boxes1, axis=1)  # (N, 1, 4)
    boxes2 = np.expand_dims(boxes2, axis=0)  # (1, M, 4)
    
    # Intersection
    inter_xmin = np.maximum(boxes1[..., 0], boxes2[..., 0])
    inter_ymin = np.maximum(boxes1[..., 1], boxes2[..., 1])
    inter_xmax = np.minimum(boxes1[..., 2], boxes2[..., 2])
    inter_ymax = np.minimum(boxes1[..., 3], boxes2[..., 3])
    
    inter_w = np.maximum(0, inter_xmax - inter_xmin)
    inter_h = np.maximum(0, inter_ymax - inter_ymin)
    inter_area = inter_w * inter_h
    
    # Union
    boxes1_area = (boxes1[..., 2] - boxes1[..., 0]) * (boxes1[..., 3] - boxes1[..., 1])
    boxes2_area = (boxes2[..., 2] - boxes2[..., 0]) * (boxes2[..., 3] - boxes2[..., 1])
    union_area = boxes1_area + boxes2_area - inter_area
    
    iou = inter_area / np.maximum(union_area, 1e-6)
    
    return iou.squeeze()


def compute_ap(
    recall: np.ndarray,
    precision: np.ndarray,
    use_07_metric: bool = False
) -> float:
    """
    Compute Average Precision (AP).
    
    Args:
        recall: Recall values
        precision: Precision values
        use_07_metric: Whether to use VOC2007 11-point interpolation
        
    Returns:
        Average Precision
    """
    if len(recall) == 0 or len(precision) == 0:
        return 0.0
    
    # Ensure recall and precision are sorted
    sorted_indices = np.argsort(recall)
    recall = recall[sorted_indices]
    precision = precision[sorted_indices]
    
    if use_07_metric:
        # VOC2007 metric: 11-point interpolation
        ap = 0.0
        for t in np.arange(0, 1.1, 0.1):
            if np.sum(recall >= t) == 0:
                p = 0
            else:
                p = np.max(precision[recall >= t])
            ap += p / 11.0
    else:
        # VOC2010+ metric: all-point interpolation
        # Add sentinel values
        mrec = np.concatenate(([0.], recall, [1.]))
        mpre = np.concatenate(([0.], precision, [0.]))
        
        # Compute precision envelope
        for i in range(mpre.size - 1, 0, -1):
            mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
        
        # Find points where recall changes
        i = np.where(mrec[1:] != mrec[:-1])[0]
        
        # Sum (\Delta recall) * precision
        ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    
    return ap


def calculate_map(
    predictions: List[Dict],
    ground_truths: List[Dict],
    iou_threshold: float = 0.5,
    num_classes: int = 20,
    use_07_metric: bool = False
) -> Tuple[float, np.ndarray, Dict]:
    """
    Calculate mean Average Precision (mAP).
    
    Args:
        predictions: List of prediction dicts with 'boxes', 'labels', 'scores'
        ground_truths: List of ground truth dicts with 'boxes', 'labels'
        iou_threshold: IoU threshold for considering a detection as correct
        num_classes: Number of classes
        use_07_metric: Whether to use VOC2007 metric
        
    Returns:
        Tuple of (mAP, AP per class, precision-recall data)
    """
    # Initialize storage for each class
    class_detections = defaultdict(list)  # {class_id: [(image_id, confidence, tp/fp)]}
    class_ground_truths = defaultdict(int)  # {class_id: count}
    
    # Collect ground truths and predictions per class
    for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
        pred_boxes = pred.get('boxes', np.array([]))
        pred_labels = pred.get('labels', np.array([]))
        pred_scores = pred.get('scores', np.array([]))
        
        gt_boxes = gt.get('boxes', np.array([]))
        gt_labels = gt.get('labels', np.array([]))
        
        # Count ground truths per class
        for label in gt_labels:
            class_ground_truths[int(label)] += 1
        
        # Track which ground truths have been matched
        gt_matched = np.zeros(len(gt_boxes), dtype=bool)
        
        # Process predictions for this image
        for pred_box, pred_label, pred_score in zip(pred_boxes, pred_labels, pred_scores):
            pred_label = int(pred_label)
            
            # Find matching ground truths of the same class
            gt_same_class = gt_labels == pred_label
            
            if not np.any(gt_same_class):
                # No ground truth of this class in this image
                class_detections[pred_label].append((img_idx, pred_score, 0))  # False positive
                continue
            
            # Compute IoU with all ground truths of the same class
            gt_boxes_same_class = gt_boxes[gt_same_class]
            ious = np.array([compute_iou(pred_box, gt_box) for gt_box in gt_boxes_same_class])
            
            # Find best matching ground truth
            max_iou_idx = np.argmax(ious)
            max_iou = ious[max_iou_idx]
            
            # Map back to original gt index
            original_gt_indices = np.where(gt_same_class)[0]
            gt_idx = original_gt_indices[max_iou_idx]
            
            # Check if this is a true positive
            if max_iou >= iou_threshold and not gt_matched[gt_idx]:
                class_detections[pred_label].append((img_idx, pred_score, 1))  # True positive
                gt_matched[gt_idx] = True
            else:
                class_detections[pred_label].append((img_idx, pred_score, 0))  # False positive
    
    # Compute AP for each class
    ap_per_class = np.zeros(num_classes)
    pr_data = {}
    
    for class_id in range(num_classes):
        detections = class_detections[class_id]
        n_gt = class_ground_truths[class_id]
        
        if n_gt == 0:
            # No ground truths for this class
            ap_per_class[class_id] = 0.0
            continue
        
        if len(detections) == 0:
            # No detections for this class
            ap_per_class[class_id] = 0.0
            continue
        
        # Sort detections by confidence (descending)
        detections = sorted(detections, key=lambda x: x[1], reverse=True)
        
        # Extract tp/fp flags
        tp = np.array([d[2] for d in detections])
        fp = 1 - tp
        
        # Compute cumulative tp and fp
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        # Compute precision and recall
        recall = tp_cumsum / n_gt
        precision = tp_cumsum / (tp_cumsum + fp_cumsum)
        
        # Compute AP
        ap = compute_ap(recall, precision, use_07_metric)
        ap_per_class[class_id] = ap
        
        # Store PR data
        pr_data[class_id] = {
            'precision': precision,
            'recall': recall,
            'ap': ap
        }
    
    # Compute mAP
    #mAP = np.mean(ap_per_class)
    # Only compute mAP over classes that have ground truths
    classes_with_gt = [i for i in range(num_classes) if class_ground_truths[i] > 0]
    if len(classes_with_gt) > 0:
        mAP = np.mean([ap_per_class[i] for i in classes_with_gt])
    else:
        mAP = 0.0
    
    return mAP, ap_per_class, pr_data


def calculate_map_range(
    predictions: List[Dict],
    ground_truths: List[Dict],
    iou_thresholds: List[float] = None,
    num_classes: int = 20
) -> float:
    """
    Calculate mAP over a range of IoU thresholds (COCO-style).
    
    Args:
        predictions: List of prediction dicts
        ground_truths: List of ground truth dicts
        iou_thresholds: List of IoU thresholds (default: 0.5:0.95:0.05)
        num_classes: Number of classes
        
    Returns:
        mAP averaged over IoU thresholds
    """
    if iou_thresholds is None:
        iou_thresholds = np.arange(0.5, 1.0, 0.05)
    
    maps = []
    for iou_thresh in iou_thresholds:
        mAP, _, _ = calculate_map(predictions, ground_truths, iou_thresh, num_classes)
        maps.append(mAP)
    
    return np.mean(maps)


def compute_precision_recall_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """
    Compute precision, recall, and F1 score.
    
    Args:
        tp: True positives
        fp: False positives
        fn: False negatives
        
    Returns:
        Tuple of (precision, recall, f1)
    """
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return precision, recall, f1


if __name__ == "__main__":
    # Example usage
    # Dummy predictions and ground truths
    predictions = [
        {
            'boxes': np.array([[10, 10, 50, 50], [60, 60, 100, 100]]),
            'labels': np.array([0, 1]),
            'scores': np.array([0.9, 0.8])
        }
    ]
    
    ground_truths = [
        {
            'boxes': np.array([[12, 12, 52, 52], [65, 65, 105, 105]]),
            'labels': np.array([0, 1])
        }
    ]
    
    mAP, ap_per_class, pr_data = calculate_map(predictions, ground_truths, iou_threshold=0.5, num_classes=20)
    print(f"mAP@0.5: {mAP:.4f}")
    print(f"AP per class: {ap_per_class[:5]}")

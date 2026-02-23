"""
PyTorch Dataset classes for Pascal VOC object detection.

Provides dataset implementations for both YOLOv5 and DETR models.
"""

import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable
import random
import logging

from voc_parser import VOCAnnotationParser, load_imageset_file

logger = logging.getLogger(__name__)


class VOCDetectionDataset(Dataset):
    """Base Pascal VOC detection dataset."""
    
    def __init__(
        self,
        root_dir: str,
        imageset_file: str,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        include_difficult: bool = False,
        data_percentage: float = 1.0,
        seed: int = 42
    ):
        """
        Initialize VOC detection dataset.
        
        Args:
            root_dir: Path to VOC root directory
            imageset_file: Path to ImageSet file (e.g., train.txt, val.txt)
            transform: Image transformations
            target_transform: Target transformations
            include_difficult: Whether to include difficult objects
            data_percentage: Percentage of data to use (0.0-1.0)
            seed: Random seed for data sampling
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.target_transform = target_transform
        self.include_difficult = include_difficult
        
        # Paths
        self.images_dir = self.root_dir / "JPEGImages"
        self.annotations_dir = self.root_dir / "Annotations"
        
        # Load image IDs from imageset file
        self.image_ids = load_imageset_file(imageset_file)
        
        # Sample subset if data_percentage < 1.0
        if data_percentage < 1.0:
            random.seed(seed)
            n_samples = int(len(self.image_ids) * data_percentage)
            self.image_ids = random.sample(self.image_ids, n_samples)
            logger.info(f"Using {len(self.image_ids)} images ({data_percentage*100:.1f}% of data)")
        
        # Initialize parser
        self.parser = VOCAnnotationParser()
        
    def __len__(self) -> int:
        return len(self.image_ids)
    
    def __getitem__(self, idx: int) -> Tuple:
        """Get item by index."""
        raise NotImplementedError("Subclasses must implement __getitem__")
    
    def get_annotation(self, idx: int) -> Dict:
        """Get annotation for a given index."""
        image_id = self.image_ids[idx]
        xml_path = self.annotations_dir / f"{image_id}.xml"
        
        # Parse annotation
        ann = self.parser.parse_xml_file(str(xml_path))
        
        # Filter out difficult objects if needed
        if not self.include_difficult:
            keep_indices = [i for i, d in enumerate(ann['difficult']) if d == 0]
            ann['boxes'] = [ann['boxes'][i] for i in keep_indices]
            ann['labels'] = [ann['labels'][i] for i in keep_indices]
            ann['difficult'] = [ann['difficult'][i] for i in keep_indices]
            ann['truncated'] = [ann['truncated'][i] for i in keep_indices]
        
        return ann
    
    def load_image(self, idx: int) -> np.ndarray:
        """Load image by index."""
        image_id = self.image_ids[idx]
        image_path = self.images_dir / f"{image_id}.jpg"
        
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        return image


class VOCYOLODataset(VOCDetectionDataset):
    """VOC dataset for YOLOv5 (returns normalized xywh format)."""
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        """
        Get item for YOLOv5.
        
        Returns:
            Tuple of (image_tensor, target_dict)
            where target_dict contains:
                - boxes: tensor of shape (N, 4) in normalized xywh format
                - labels: tensor of shape (N,)
                - image_id: str
        """
        # Load image
        image = self.load_image(idx)
        
        # Get annotation
        ann = self.get_annotation(idx)
        
        boxes = np.array(ann['boxes'], dtype=np.float32) if ann['boxes'] else np.zeros((0, 4), dtype=np.float32)
        labels = np.array(ann['labels'], dtype=np.int64) if ann['labels'] else np.zeros((0,), dtype=np.int64)
        
        # Apply transform if available
        if self.transform is not None:
            transformed = self.transform(
                image=image,
                bboxes=boxes.tolist() if len(boxes) > 0 else [],
                labels=labels.tolist() if len(labels) > 0 else []
            )
            image = transformed['image']
            boxes = np.array(transformed['bboxes'], dtype=np.float32) if transformed['bboxes'] else np.zeros((0, 4), dtype=np.float32)
            labels = np.array(transformed['labels'], dtype=np.int64) if transformed['labels'] else np.zeros((0,), dtype=np.int64)
        
        # Convert boxes to YOLO format (normalized xywh)
        # Note: This assumes boxes are still in absolute coordinates after transform
        # The transform should handle normalization
        
        target = {
            'boxes': torch.as_tensor(boxes, dtype=torch.float32),
            'labels': torch.as_tensor(labels, dtype=torch.int64),
            'image_id': self.image_ids[idx]
        }
        
        return image, target


class VOCCOCODataset(VOCDetectionDataset):
    """VOC dataset in COCO format for DETR and similar models."""
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        """
        Get item in COCO format for DETR.
        
        Returns:
            Tuple of (image_tensor, target_dict)
            where target_dict contains:
                - boxes: tensor of shape (N, 4) in normalized cxcywh format
                - labels: tensor of shape (N,) with class indices
                - image_id: int
                - orig_size: tensor [height, width]
                - size: tensor [height, width] (after transform)
        """
        # Load image
        image = self.load_image(idx)
        orig_h, orig_w = image.shape[:2]
        
        # Get annotation
        ann = self.get_annotation(idx)
        
        boxes = np.array(ann['boxes'], dtype=np.float32) if ann['boxes'] else np.zeros((0, 4), dtype=np.float32)
        labels = np.array(ann['labels'], dtype=np.int64) if ann['labels'] else np.zeros((0,), dtype=np.int64)
        
        # Apply transform
        if self.transform is not None:
            transformed = self.transform(
                image=image,
                bboxes=boxes.tolist() if len(boxes) > 0 else [],
                labels=labels.tolist() if len(labels) > 0 else []
            )
            image = transformed['image']
            boxes = np.array(transformed['bboxes'], dtype=np.float32) if transformed['bboxes'] else np.zeros((0, 4), dtype=np.float32)
            labels = np.array(transformed['labels'], dtype=np.int64) if transformed['labels'] else np.zeros((0,), dtype=np.int64)
        
        # Get transformed size
        if isinstance(image, torch.Tensor):
            h, w = image.shape[-2:]
        else:
            h, w = image.shape[:2]
        
        # Convert boxes to normalized cxcywh format for DETR
        if len(boxes) > 0:
            # Boxes from transform should be in pixel coordinates
            # Convert to normalized cxcywh
            boxes_cxcywh = []
            for box in boxes:
                xmin, ymin, xmax, ymax = box
                cx = (xmin + xmax) / 2 / w
                cy = (ymin + ymax) / 2 / h
                width = (xmax - xmin) / w
                height = (ymax - ymin) / h
                boxes_cxcywh.append([cx, cy, width, height])
            boxes = np.array(boxes_cxcywh, dtype=np.float32)
        
        target = {
            'boxes': torch.as_tensor(boxes, dtype=torch.float32),
            'labels': torch.as_tensor(labels, dtype=torch.int64),
            'image_id': torch.tensor([idx]),
            'orig_size': torch.as_tensor([orig_h, orig_w]),
            'size': torch.as_tensor([h, w])
        }
        
        return image, target


def collate_fn_yolo(batch: List[Tuple]) -> Tuple:
    """
    Collate function for YOLOv5 DataLoader.
    
    Args:
        batch: List of (image, target) tuples
        
    Returns:
        Batched images and targets
    """
    images = []
    targets = []
    
    for img, target in batch:
        images.append(img)
        targets.append(target)
    
    images = torch.stack(images, 0)
    
    return images, targets


def collate_fn_detr(batch: List[Tuple]) -> Tuple:
    """
    Collate function for DETR DataLoader.
    
    Args:
        batch: List of (image, target) tuples
        
    Returns:
        Batched images and list of targets
    """
    images = []
    targets = []
    
    for img, target in batch:
        images.append(img)
        targets.append(target)
    
    # Stack images
    images = torch.stack(images, 0)
    
    return images, targets


if __name__ == "__main__":
    # Example usage
    from augmentation import DetectionAugmentation
    
    # Create augmentation
    aug = DetectionAugmentation()
    train_transform = aug.get_train_transforms(img_size=640)
    
    # Create dataset
    dataset = VOCYOLODataset(
        root_dir="/VOC2012_train_val",
        imageset_file="/VOC2012_train_val/ImageSets/Main/train.txt",
        transform=train_transform,
        data_percentage=0.1,
        seed=42
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Get a sample
    image, target = dataset[0]
    print(f"Image shape: {image.shape}")
    print(f"Target boxes shape: {target['boxes'].shape}")
    print(f"Target labels shape: {target['labels'].shape}")

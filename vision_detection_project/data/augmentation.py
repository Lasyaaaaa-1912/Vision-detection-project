"""
Data augmentation pipeline for object detection.

Uses Albumentations library for robust, bounding-box-aware augmentations.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional


class DetectionAugmentation:
    """Data augmentation pipeline for object detection."""
    
    @staticmethod
    def get_train_transforms(img_size: int = 640, advanced: bool = True) -> A.Compose:
        """
        Get training augmentations.
        
        Args:
            img_size: Target image size
            advanced: Whether to use advanced augmentations
            
        Returns:
            Albumentations composition
        """
        if advanced:
            transforms = [
                # Resize
                A.LongestMaxSize(max_size=img_size),
                A.PadIfNeeded(
                    min_height=img_size,
                    min_width=img_size,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=0
                ),
                
                # Spatial augmentations
                A.HorizontalFlip(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.1,
                    scale_limit=0.2,
                    rotate_limit=15,
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.5
                ),
                A.RandomSizedBBoxSafeCrop(
                    height=img_size,
                    width=img_size,
                    erosion_rate=0.2,
                    p=0.3
                ),
                
                # Color/brightness augmentations
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                ),
                A.HueSaturationValue(
                    hue_shift_limit=15,
                    sat_shift_limit=25,
                    val_shift_limit=15,
                    p=0.5
                ),
                A.RGBShift(r_shift_limit=15, g_shift_limit=15, b_shift_limit=15, p=0.3),
                
                # Noise and blur
                A.OneOf([
                    A.GaussNoise(var_limit=(10, 50), p=0.5),
                    A.GaussianBlur(blur_limit=(3, 5), p=0.5),
                    A.MotionBlur(blur_limit=5, p=0.5),
                ], p=0.3),
                
                # Weather effects
                A.OneOf([
                    A.RandomRain(p=0.3),
                    A.RandomFog(p=0.3),
                    A.RandomSunFlare(p=0.2),
                ], p=0.1),
                
                # Normalization
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                    max_pixel_value=255.0
                ),
                ToTensorV2()
            ]
        else:
            transforms = [
                A.Resize(height=img_size, width=img_size),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.3),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                    max_pixel_value=255.0
                ),
                ToTensorV2()
            ]
        
        return A.Compose(
            transforms,
            bbox_params=A.BboxParams(
                format='pascal_voc',
                label_fields=['labels'],
                min_area=1.0,
                min_visibility=0.3
            )
        )
    
    @staticmethod
    def get_val_transforms(img_size: int = 640) -> A.Compose:
        """
        Get validation/test augmentations (minimal, only resize and normalize).
        
        Args:
            img_size: Target image size
            
        Returns:
            Albumentations composition
        """
        transforms = [
            A.Resize(height=img_size, width=img_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0
            ),
            ToTensorV2()
        ]
        
        return A.Compose(
            transforms,
            bbox_params=A.BboxParams(
                format='pascal_voc',
                label_fields=['labels'],
                min_area=1.0,
                min_visibility=0.1
            )
        )
    
    @staticmethod
    def get_detr_transforms(is_train: bool = True, img_size: Tuple[int, int] = (800, 800)) -> A.Compose:
        """
        Get DETR-specific augmentations.
        DETR uses variable image sizes during training.
        
        Args:
            is_train: Whether this is for training
            img_size: Target image size (height, width)
            
        Returns:
            Albumentations composition
        """
        if is_train:
            transforms = [
                # DETR uses random resizing
                A.RandomScale(scale_limit=0.5, p=1.0),
                A.LongestMaxSize(max_size=max(img_size)),
                A.PadIfNeeded(
                    min_height=img_size[0],
                    min_width=img_size[1],
                    border_mode=cv2.BORDER_CONSTANT,
                    value=0
                ),
                A.HorizontalFlip(p=0.5),
                
                # Color augmentations
                A.ColorJitter(
                    brightness=0.4,
                    contrast=0.4,
                    saturation=0.4,
                    hue=0.1,
                    p=0.8
                ),
                
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                    max_pixel_value=255.0
                ),
                ToTensorV2()
            ]
        else:
            transforms = [
                A.LongestMaxSize(max_size=max(img_size)),
                A.PadIfNeeded(
                    min_height=img_size[0],
                    min_width=img_size[1],
                    border_mode=cv2.BORDER_CONSTANT,
                    value=0
                ),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                    max_pixel_value=255.0
                ),
                ToTensorV2()
            ]
        
        return A.Compose(
            transforms,
            bbox_params=A.BboxParams(
                format='pascal_voc',
                label_fields=['labels'],
                min_area=1.0,
                min_visibility=0.1
            )
        )


def visualize_augmentation(image: np.ndarray, boxes: List[List[float]], 
                          labels: List[int], transform: A.Compose) -> Tuple:
    """
    Apply augmentation and return transformed image and annotations.
    
    Args:
        image: Input image (HWC format)
        boxes: Bounding boxes in pascal_voc format [xmin, ymin, xmax, ymax]
        labels: Class labels
        transform: Albumentations transform
        
    Returns:
        Tuple of (transformed_image, transformed_boxes, transformed_labels)
    """
    transformed = transform(image=image, bboxes=boxes, labels=labels)
    return transformed['image'], transformed['bboxes'], transformed['labels']


if __name__ == "__main__":
    # Example usage
    aug = DetectionAugmentation()
    
    # Get training transforms
    train_transform = aug.get_train_transforms(img_size=640, advanced=True)
    
    # Get validation transforms
    val_transform = aug.get_val_transforms(img_size=640)
    
    print("Training transforms:")
    print(train_transform)
    print("\nValidation transforms:")
    print(val_transform)

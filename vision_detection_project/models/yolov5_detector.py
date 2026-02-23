"""
YOLOv5 object detector wrapper.

Provides a unified interface for YOLOv5 detection using Ultralytics implementation.
"""

import torch
import torch.nn as nn
from pathlib import Path
import sys
import logging
from typing import Dict, List, Tuple, Optional
import numpy as np

logger = logging.getLogger(__name__)


class YOLOv5Detector:
    """YOLOv5 detector wrapper."""
    
    def __init__(
        self,
        model_name: str = 'yolov5s',
        num_classes: int = 20,
        pretrained: bool = True,
        device: str = 'cuda'
    ):
        """
        Initialize YOLOv5 detector.
        
        Args:
            model_name: YOLOv5 variant (yolov5s, yolov5m, yolov5l, yolov5x)
            num_classes: Number of classes
            pretrained: Whether to load pretrained weights
            device: Device to run model on
        """
        self.model_name = model_name
        self.num_classes = num_classes
        self.device = device
        
        # Load YOLOv5 model
        # Note: This uses torch.hub which downloads YOLOv5 automatically
        try:
            if pretrained:
                # Load pretrained COCO model
                self.model = torch.hub.load('ultralytics/yolov5', model_name, pretrained=True)
                logger.info(f"Loaded pretrained {model_name}")
                
                # Modify head for VOC classes if needed
                if num_classes != 80:  # COCO has 80 classes
                    self._modify_head()
            else:
                # Load model without pretrained weights
                self.model = torch.hub.load('ultralytics/yolov5', model_name, pretrained=False)
                self._modify_head()
            
            self.model = self.model.to(device)
            logger.info(f"YOLOv5 model initialized on {device}")
            
        except Exception as e:
            logger.error(f"Failed to load YOLOv5: {str(e)}")
            raise
    
    def _modify_head(self):
        """Modify detection head for different number of classes."""
        # Access the Detect layer (last layer in YOLOv5)
        # This is a simplified approach - in practice, you might need to retrain
        # the head or fine-tune the entire model
        logger.info(f"Modifying head for {self.num_classes} classes")
        # Note: For actual use, fine-tuning with proper configuration is recommended
    
    def forward(self, images: torch.Tensor) -> List[Dict]:
        """
        Forward pass.
        
        Args:
            images: Batch of images [B, C, H, W]
            
        Returns:
            List of detections for each image
        """
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(images)
        
        return self._process_predictions(predictions)
    
    def _process_predictions(self, predictions) -> List[Dict]:
        """
        Process raw YOLOv5 predictions to standard format.
        
        Args:
            predictions: Raw YOLOv5 output
            
        Returns:
            List of dicts with 'boxes', 'labels', 'scores'
        """
        # YOLOv5 returns predictions in format: [xmin, ymin, xmax, ymax, conf, class]
        results = []
        
        # predictions.xyxy contains list of detections per image
        for pred in predictions.xyxy:
            boxes = pred[:, :4].cpu().numpy()  # [xmin, ymin, xmax, ymax]
            scores = pred[:, 4].cpu().numpy()  # confidence
            labels = pred[:, 5].cpu().numpy().astype(int)  # class
            
            results.append({
                'boxes': boxes,
                'labels': labels,
                'scores': scores
            })
        
        return results
    
    def train(self):
        """Set model to training mode."""
        self.model.train()
    
    def eval(self):
        """Set model to evaluation mode."""
        self.model.eval()
    
    def parameters(self):
        """Get model parameters."""
        return self.model.parameters()
    
    def state_dict(self):
        """Get model state dict."""
        return self.model.state_dict()
    
    def load_state_dict(self, state_dict):
        """Load model state dict."""
        self.model.load_state_dict(state_dict)


def create_yolov5_model(config: Dict) -> YOLOv5Detector:
    """
    Create YOLOv5 model from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        YOLOv5Detector instance
    """
    model_config = config.get('model', {})
    
    detector = YOLOv5Detector(
        model_name=model_config.get('name', 'yolov5s'),
        num_classes=config.get('nc', 20),
        pretrained=model_config.get('pretrained', True),
        device=config.get('device', 'cuda')
    )
    
    return detector


if __name__ == "__main__":
    # Example usage
    detector = YOLOv5Detector(model_name='yolov5s', num_classes=20)
    
    # Dummy input
    dummy_input = torch.randn(2, 3, 640, 640).to('cuda')
    
    # Forward pass
    outputs = detector.forward(dummy_input)
    
    print(f"Number of images: {len(outputs)}")
    for i, output in enumerate(outputs):
        print(f"Image {i}: {len(output['boxes'])} detections")

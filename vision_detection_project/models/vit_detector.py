"""
DETR (DEtection TRansformer) object detector wrapper.

Provides a unified interface for DETR detection using Hugging Face transformers.
"""

import torch
import torch.nn as nn
from transformers import DetrForObjectDetection, DetrImageProcessor
from typing import Dict, List, Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)


class DETRDetector:
    """DETR detector wrapper."""
    
    def __init__(
        self,
        model_name: str = 'facebook/detr-resnet-50',
        num_classes: int = 20,
        pretrained: bool = True,
        device: str = 'cuda'
    ):
        """
        Initialize DETR detector.
        
        Args:
            model_name: DETR model variant from Hugging Face
            num_classes: Number of classes
            pretrained: Whether to load pretrained weights
            device: Device to run model on
        """
        self.model_name = model_name
        self.num_classes = num_classes
        self.device = device
        
        try:
            # Load DETR model
            if pretrained:
                self.model = DetrForObjectDetection.from_pretrained(
                    model_name,
                    num_labels=num_classes,
                    ignore_mismatched_sizes=True  # Allow head modification
                )
                logger.info(f"Loaded pretrained {model_name}")
            else:
                # Load architecture without pretrained weights
                config = DetrForObjectDetection.config_class.from_pretrained(model_name)
                config.num_labels = num_classes
                self.model = DetrForObjectDetection(config)
                logger.info(f"Created {model_name} from scratch")
            
            self.model = self.model.to(device)
            
            # Load image processor
            self.processor = DetrImageProcessor.from_pretrained(model_name)
            
            logger.info(f"DETR model initialized on {device}")
            
        except Exception as e:
            logger.error(f"Failed to load DETR: {str(e)}")
            raise
    
    def forward(
        self,
        images: torch.Tensor,
        targets: Optional[List[Dict]] = None
    ) -> Dict:
        """
        Forward pass.
        
        Args:
            images: Batch of images [B, C, H, W]
            targets: Ground truth targets for training (optional)
            
        Returns:
            Model outputs (dict with logits and boxes)
        """
        if targets is not None:
            # Training mode
            outputs = self.model(pixel_values=images, labels=targets)
        else:
            # Inference mode
            outputs = self.model(pixel_values=images)
        
        return outputs
    
    def predict(
        self,
        images: torch.Tensor,
        threshold: float = 0.7
    ) -> List[Dict]:
        """
        Run prediction and post-process results.
        
        Args:
            images: Batch of images [B, C, H, W]
            threshold: Confidence threshold for detections
            
        Returns:
            List of dicts with 'boxes', 'labels', 'scores'
        """
        self.model.eval()
        
        with torch.no_grad():
            outputs = self.model(pixel_values=images)
        
        # Post-process predictions
        results = self._post_process(outputs, threshold)
        
        return results
    
    def _post_process(
        self,
        outputs,
        threshold: float = 0.7
    ) -> List[Dict]:
        """
        Post-process DETR outputs.
        
        Args:
            outputs: Raw DETR outputs
            threshold: Confidence threshold
            
        Returns:
            List of processed detections
        """
        # Get predictions
        logits = outputs.logits  # [batch, num_queries, num_classes + 1]
        boxes = outputs.pred_boxes  # [batch, num_queries, 4] in cxcywh normalized format
        
        # Convert to probabilities
        probs = logits.softmax(-1)  # [batch, num_queries, num_classes + 1]
        
        results = []
        
        for prob, box in zip(probs, boxes):
            # Get scores and labels (excluding no-object class)
            scores, labels = prob[:, :-1].max(-1)
            
            # Filter by threshold
            keep = scores > threshold
            
            boxes_keep = box[keep].cpu().numpy()
            scores_keep = scores[keep].cpu().numpy()
            labels_keep = labels[keep].cpu().numpy()
            
            # Convert boxes from cxcywh to xyxy format
            # Note: boxes are in normalized coordinates [0, 1]
            # They need to be converted to absolute coordinates based on image size
            boxes_xyxy = self._box_cxcywh_to_xyxy(boxes_keep)
            
            results.append({
                'boxes': boxes_xyxy,
                'labels': labels_keep,
                'scores': scores_keep
            })
        
        return results
    
    @staticmethod
    def _box_cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
        """
        Convert boxes from [cx, cy, w, h] to [xmin, ymin, xmax, ymax].
        
        Args:
            boxes: Boxes in cxcywh format (normalized)
            
        Returns:
            Boxes in xyxy format (normalized)
        """
        if len(boxes) == 0:
            return boxes
        
        cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        
        xmin = cx - w / 2
        ymin = cy - h / 2
        xmax = cx + w / 2
        ymax = cy + h / 2
        
        return np.stack([xmin, ymin, xmax, ymax], axis=1)
    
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


def create_detr_model(config: Dict) -> DETRDetector:
    """
    Create DETR model from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        DETRDetector instance
    """
    model_config = config.get('model', {})
    
    detector = DETRDetector(
        model_name=model_config.get('name', 'facebook/detr-resnet-50'),
        num_classes=config.get('nc', 20),
        pretrained=model_config.get('pretrained', True),
        device=config.get('device', 'cuda')
    )
    
    return detector


if __name__ == "__main__":
    # Example usage
    detector = DETRDetector(model_name='facebook/detr-resnet-50', num_classes=20)
    
    # Dummy input
    dummy_input = torch.randn(2, 3, 800, 800).to('cuda')
    
    # Forward pass
    outputs = detector.predict(dummy_input, threshold=0.7)
    
    print(f"Number of images: {len(outputs)}")
    for i, output in enumerate(outputs):
        print(f"Image {i}: {len(output['boxes'])} detections")

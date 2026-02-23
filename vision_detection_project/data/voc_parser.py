"""
Pascal VOC XML Annotation Parser

Parses Pascal VOC format XML annotation files to extract:
- Image metadata (filename, size)
- Bounding boxes (xmin, ymin, xmax, ymax)
- Class labels
- Difficulty and truncation flags
"""

import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class VOCAnnotationParser:
    """Parser for Pascal VOC XML annotation files."""
    
    # VOC 2012 class names (20 classes)
    VOC_CLASSES = [
        'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
        'bus', 'car', 'cat', 'chair', 'cow',
        'diningtable', 'dog', 'horse', 'motorbike', 'person',
        'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
    ]
    
    def __init__(self, class_names: Optional[List[str]] = None):
        """
        Initialize the parser.
        
        Args:
            class_names: List of class names. If None, uses VOC_CLASSES.
        """
        self.class_names = class_names or self.VOC_CLASSES
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.class_names)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
        
    def parse_xml_file(self, xml_path: str) -> Dict:
        """
        Parse a single VOC XML annotation file.
        
        Args:
            xml_path: Path to the XML annotation file
            
        Returns:
            Dictionary containing:
                - filename: Image filename
                - width: Image width
                - height: Image height
                - depth: Image depth (channels)
                - boxes: List of bounding boxes [[xmin, ymin, xmax, ymax], ...]
                - labels: List of class indices
                - difficult: List of difficulty flags
                - truncated: List of truncation flags
        """
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            # Parse image metadata
            size = root.find('size')
            width = int(size.find('width').text)
            height = int(size.find('height').text)
            depth = int(size.find('depth').text)
            
            filename = root.find('filename').text
            
            # Parse all objects
            boxes = []
            labels = []
            difficult_flags = []
            truncated_flags = []
            
            for obj in root.findall('object'):
                # Get class name and convert to index
                class_name = obj.find('name').text
                if class_name not in self.class_to_idx:
                    logger.warning(f"Unknown class '{class_name}' in {xml_path}. Skipping.")
                    continue
                    
                label = self.class_to_idx[class_name]
                
                # Get bounding box
                bbox = obj.find('bndbox')
                xmin = float(bbox.find('xmin').text)
                ymin = float(bbox.find('ymin').text)
                xmax = float(bbox.find('xmax').text)
                ymax = float(bbox.find('ymax').text)
                
                # Get flags
                difficult = obj.find('difficult')
                difficult = int(difficult.text) if difficult is not None else 0
                
                truncated = obj.find('truncated')
                truncated = int(truncated.text) if truncated is not None else 0
                
                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(label)
                difficult_flags.append(difficult)
                truncated_flags.append(truncated)
            
            return {
                'filename': filename,
                'width': width,
                'height': height,
                'depth': depth,
                'boxes': boxes,
                'labels': labels,
                'difficult': difficult_flags,
                'truncated': truncated_flags
            }
            
        except Exception as e:
            logger.error(f"Error parsing {xml_path}: {str(e)}")
            raise
    
    def parse_multiple(self, xml_paths: List[str]) -> List[Dict]:
        """
        Parse multiple XML files.
        
        Args:
            xml_paths: List of paths to XML files
            
        Returns:
            List of annotation dictionaries
        """
        annotations = []
        for xml_path in xml_paths:
            try:
                ann = self.parse_xml_file(xml_path)
                annotations.append(ann)
            except Exception as e:
                logger.error(f"Failed to parse {xml_path}: {str(e)}")
                continue
        return annotations
    
    @staticmethod
    def box_to_normalized(boxes: List[List[float]], img_width: int, img_height: int) -> List[List[float]]:
        """
        Convert absolute pixel coordinates to normalized [0, 1] coordinates.
        
        Args:
            boxes: List of boxes in [xmin, ymin, xmax, ymax] format
            img_width: Image width
            img_height: Image height
            
        Returns:
            List of normalized boxes
        """
        normalized = []
        for box in boxes:
            xmin, ymin, xmax, ymax = box
            normalized.append([
                xmin / img_width,
                ymin / img_height,
                xmax / img_width,
                ymax / img_height
            ])
        return normalized
    
    @staticmethod
    def box_to_cxcywh(boxes: List[List[float]]) -> List[List[float]]:
        """
        Convert boxes from [xmin, ymin, xmax, ymax] to [cx, cy, w, h] format.
        
        Args:
            boxes: List of boxes in [xmin, ymin, xmax, ymax] format
            
        Returns:
            List of boxes in [cx, cy, w, h] format
        """
        cxcywh = []
        for box in boxes:
            xmin, ymin, xmax, ymax = box
            cx = (xmin + xmax) / 2
            cy = (ymin + ymax) / 2
            w = xmax - xmin
            h = ymax - ymin
            cxcywh.append([cx, cy, w, h])
        return cxcywh
    
    @staticmethod
    def box_to_yolo_format(boxes: List[List[float]], img_width: int, img_height: int) -> List[List[float]]:
        """
        Convert boxes to YOLO format: normalized [cx, cy, w, h].
        
        Args:
            boxes: List of boxes in [xmin, ymin, xmax, ymax] format
            img_width: Image width
            img_height: Image height
            
        Returns:
            List of boxes in YOLO format (normalized [cx, cy, w, h])
        """
        yolo_boxes = []
        for box in boxes:
            xmin, ymin, xmax, ymax = box
            
            # Convert to center coordinates and dimensions
            cx = (xmin + xmax) / 2
            cy = (ymin + ymax) / 2
            w = xmax - xmin
            h = ymax - ymin
            
            # Normalize
            cx /= img_width
            cy /= img_height
            w /= img_width
            h /= img_height
            
            yolo_boxes.append([cx, cy, w, h])
        
        return yolo_boxes


def load_imageset_file(imageset_path: str) -> List[str]:
    """
    Load image IDs from a VOC ImageSet file.
    
    Args:
        imageset_path: Path to the ImageSet text file
        
    Returns:
        List of image IDs
    """
    with open(imageset_path, 'r') as f:
        # VOC ImageSet files have format: "image_id annotation_flag"
        # We only need the image IDs
        image_ids = []
        for line in f:
            line = line.strip()
            if line:
                # Split and take first part (image_id)
                parts = line.split()
                if parts:
                    image_ids.append(parts[0])
    return image_ids


if __name__ == "__main__":
    # Example usage
    parser = VOCAnnotationParser()
    
    # Parse a single annotation
    ann = parser.parse_xml_file("/path/to/annotation.xml")
    print(f"Parsed annotation: {ann['filename']}")
    print(f"  Image size: {ann['width']}x{ann['height']}")
    print(f"  Number of objects: {len(ann['boxes'])}")
    print(f"  Labels: {ann['labels']}")
    print(f"  Boxes: {ann['boxes']}")

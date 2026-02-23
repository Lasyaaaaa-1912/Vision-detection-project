"""
Evaluation pipeline for object detection models.

Runs comprehensive evaluation including mAP, per-class AP, inference time, and generates visualizations.
"""

import argparse
import torch
import numpy as np
from pathlib import Path
import sys
import json
import time
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import setup_logger, load_yaml_config, plot_pr_curve, plot_confusion_matrix
from data import VOCCOCODataset, VOCYOLODataset, DetectionAugmentation, collate_fn_detr, collate_fn_yolo
from models import YOLOv5Detector, DETRDetector, load_checkpoint
from metrics import calculate_map, calculate_map_range, compute_iou_batch
from torch.utils.data import DataLoader


def evaluate_model(
    model_type: str,
    checkpoint_path: str,
    config_path: str,
    data_split: str = 'val',
    save_dir: str = 'results/evaluation',
    device: str = 'cuda'
):
    """
    Evaluate a trained model.
    
    Args:
        model_type: 'yolov5' or 'detr'
        checkpoint_path: Path to model checkpoint
        config_path: Path to config file
        data_split: Data split to evaluate on ('train', 'val', 'test')
        save_dir: Directory to save results
        device: Device to use
    """
    # Create save directory
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logger
    logger = setup_logger('evaluation', log_file=str(save_dir / 'evaluation.log'))
    logger.info(f"Evaluating {model_type} model...")
    
    # Load config
    config = load_yaml_config(config_path)
    
    # Create model
    logger.info("Loading model...")
    if model_type == 'yolov5':
        model = YOLOv5Detector(
            model_name=config['model']['name'],
            num_classes=config['nc'],
            pretrained=False,
            device=device
        )
        # Load checkpoint manually for YOLOv5
        # model.load_state_dict(torch.load(checkpoint_path))
        dataset_class = VOCYOLODataset
        collate_fn = collate_fn_yolo
    else:  # detr
        model = DETRDetector(
            model_name=config['model']['name'],
            num_classes=config['nc'],
            pretrained=False,
            device=device
        )
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.model.load_state_dict(checkpoint['model_state_dict'])
        dataset_class = VOCCOCODataset
        collate_fn = collate_fn_detr
    
    model.eval()
    logger.info(f"Loaded checkpoint from {checkpoint_path}")
    
    # Create dataset
    logger.info("Creating dataset...")
    aug = DetectionAugmentation()
    
    if model_type == 'yolov5':
        transform = aug.get_val_transforms(img_size=640)
    else:
        transform = aug.get_detr_transforms(is_train=False, img_size=(800, 800))
    
    imageset_file = f"{config['dataset']['imagesets_path']}/{data_split}.txt"
    
    dataset = dataset_class(
        root_dir=config['dataset']['val_path'].replace('/JPEGImages', ''),
        imageset_file=imageset_file,
        transform=transform,
        seed=config.get('seed', 42)
    )
    
    data_loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_fn
    )
    
    logger.info(f"Dataset: {len(dataset)} images")
    
    # Run inference and collect predictions
    logger.info("Running inference...")
    all_predictions = []
    all_ground_truths = []
    inference_times = []
    
    with torch.no_grad():
        for images, targets in tqdm(data_loader, desc='Evaluating'):
            images = images.to(device)
            
            # Measure inference time
            start_time = time.time()
            
            if model_type == 'yolov5':
                predictions = model.forward(images)
            else:
                predictions = model.predict(images, threshold=0.5)
            
            inference_time = time.time() - start_time
            inference_times.append(inference_time / len(images))  # Per image
            
            # Collect predictions and ground truths
            for pred, target in zip(predictions, targets):
                all_predictions.append(pred)
                all_ground_truths.append({
                    'boxes': target['boxes'].cpu().numpy(),
                    'labels': target['labels'].cpu().numpy()
                })
    
    # Calculate metrics
    logger.info("Calculating metrics...")
    
    # mAP@0.5
    map_50, ap_per_class, pr_data = calculate_map(
        all_predictions,
        all_ground_truths,
        iou_threshold=0.5,
        num_classes=config['nc']
    )
    
    # mAP@0.5:0.95
    map_50_95 = calculate_map_range(
        all_predictions,
        all_ground_truths,
        num_classes=config['nc']
    )
    
    # Inference stats
    avg_inference_time = np.mean(inference_times)
    fps = 1.0 / avg_inference_time
    
    # Log results
    logger.info("=" * 60)
    logger.info("Evaluation Results:")
    logger.info("=" * 60)
    logger.info(f"mAP@0.5: {map_50:.4f}")
    logger.info(f"mAP@0.5:0.95: {map_50_95:.4f}")
    logger.info(f"Inference Time: {avg_inference_time*1000:.2f} ms/image")
    logger.info(f"FPS: {fps:.2f}")
    logger.info("=" * 60)
    
    # Log per-class AP
    logger.info("\nPer-class AP@0.5:")
    class_names = config['names']
    for i, ap in enumerate(ap_per_class):
        logger.info(f"  {class_names[i]:15s}: {ap:.4f}")
    
    # Save results to JSON
    results = {
        'model_type': model_type,
        'checkpoint': str(checkpoint_path),
        'data_split': data_split,
        'mAP@0.5': float(map_50),
        'mAP@0.5:0.95': float(map_50_95),
        'inference_time_ms': float(avg_inference_time * 1000),
        'fps': float(fps),
        'per_class_ap': {class_names[i]: float(ap) for i, ap in enumerate(ap_per_class)}
    }
    
    with open(save_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\nResults saved to {save_dir / 'results.json'}")
    
    # Generate visualizations
    logger.info("Generating visualizations...")
    
    # Plot PR curves for a few classes
    for class_id in [14]:  # Person class
        if class_id in pr_data:
            plot_pr_curve(
                pr_data[class_id]['precision'],
                pr_data[class_id]['recall'],
                pr_data[class_id]['ap'],
                class_name=class_names[class_id],
                save_path=str(save_dir / f'pr_curve_class_{class_id}.png')
            )
    
    logger.info("Evaluation completed!")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Evaluate object detection model')
    parser.add_argument('--model', type=str, required=True, choices=['yolov5', 'detr'],
                        help='Model type')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to config file')
    parser.add_argument('--data-split', type=str, default='val', choices=['train', 'val', 'test'],
                        help='Data split to evaluate on')
    parser.add_argument('--save-dir', type=str, default='results/evaluation',
                        help='Directory to save results')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')
    
    args = parser.parse_args()
    
    evaluate_model(
        model_type=args.model,
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        data_split=args.data_split,
        save_dir=args.save_dir,
        device=args.device
    )


if __name__ == '__main__':
    main()

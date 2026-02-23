"""
Main entry point for the vision detection project.

Provides CLI for training, evaluation, and experiments.
"""

import argparse
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='CNN vs Transformer Object Detection Comparison',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train YOLOv5 on full dataset
  python main.py train --model yolov5 --config configs/yolov5_voc.yaml
  
  # Train DETR on 50% of data
  python main.py train --model detr --config configs/detr_voc.yaml --data-percent 0.5
  
  # Evaluate a trained model
  python main.py evaluate --model yolov5 --checkpoint results/checkpoints/yolov5/best.pt
  
  # Run all limited-data experiments
  python main.py experiment --config configs/experiment_configs.yaml
  
  # Compare two models
  python main.py compare --yolov5 results/checkpoints/yolov5/best.pt --detr results/checkpoints/detr/best.pt
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train a model')
    train_parser.add_argument('--model', type=str, required=True, choices=['yolov5', 'detr'],
                              help='Model type to train')
    train_parser.add_argument('--config', type=str, required=True,
                              help='Path to config file')
    train_parser.add_argument('--data-percent', type=float, default=1.0,
                              help='Percentage of training data to use (0.0-1.0)')
    train_parser.add_argument('--epochs', type=int, default=None,
                              help='Number of epochs (overrides config)')
    train_parser.add_argument('--batch-size', type=int, default=None,
                              help='Batch size (overrides config)')
    train_parser.add_argument('--save-dir', type=str, default='results/checkpoints',
                              help='Directory to save checkpoints')
    train_parser.add_argument('--resume', type=str, default=None,
                              help='Path to checkpoint to resume from')
    train_parser.add_argument('--device', type=str, default='cuda',
                              help='Device to use (cuda or cpu)')
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate a trained model')
    eval_parser.add_argument('--model', type=str, required=True, choices=['yolov5', 'detr'],
                             help='Model type')
    eval_parser.add_argument('--checkpoint', type=str, required=True,
                             help='Path to model checkpoint')
    eval_parser.add_argument('--config', type=str, required=True,
                             help='Path to config file')
    eval_parser.add_argument('--data-split', type=str, default='val', choices=['train', 'val', 'test'],
                             help='Data split to evaluate on')
    eval_parser.add_argument('--save-dir', type=str, default='results/evaluation',
                             help='Directory to save results')
    eval_parser.add_argument('--device', type=str, default='cuda',
                             help='Device to use')
    
    # Experiment command
    exp_parser = subparsers.add_parser('experiment', help='Run limited-data experiments')
    exp_parser.add_argument('--config', type=str, required=True,
                            help='Path to experiment config file')
    exp_parser.add_argument('--models', type=str, nargs='+', default=['yolov5', 'detr'],
                            help='Models to experiment with')
    exp_parser.add_argument('--device', type=str, default='cuda',
                            help='Device to use')
    
    # Compare command
    comp_parser = subparsers.add_parser('compare', help='Compare two models')
    comp_parser.add_argument('--yolov5', type=str, required=True,
                             help='Path to YOLOv5 checkpoint')
    comp_parser.add_argument('--detr', type=str, required=True,
                             help='Path to DETR checkpoint')
    comp_parser.add_argument('--config-yolov5', type=str, default='configs/yolov5_voc.yaml',
                             help='YOLOv5 config file')
    comp_parser.add_argument('--config-detr', type=str, default='configs/detr_voc.yaml',
                             help='DETR config file')
    comp_parser.add_argument('--save-dir', type=str, default='results/comparison',
                             help='Directory to save comparison results')
    
    # Visualize command
    viz_parser = subparsers.add_parser('visualize', help='Generate visualizations')
    viz_parser.add_argument('--results-dir', type=str, required=True,
                            help='Directory containing results')
    viz_parser.add_argument('--save-dir', type=str, default='results/plots',
                            help='Directory to save plots')
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    # Execute command
    if args.command == 'train':
        from training import train_cnn, train_vit
        if args.model == 'yolov5':
            print(f"Training YOLOv5 with {args.data_percent*100:.0f}% of data...")
            print("Please use: python training/train_cnn.py")
        else:
            print(f"Training DETR with {args.data_percent*100:.0f}% of data...")
            print("Please use: python training/train_vit.py")
    
    elif args.command == 'evaluate':
        print(f"Evaluating {args.model} on {args.data_split} set...")
        print("Please use: python evaluation/evaluate.py")
    
    elif args.command == 'experiment':
        print("Running limited-data experiments...")
        print("Please use: python experiments/limited_data.py")
    
    elif args.command == 'compare':
        print("Comparing YOLOv5 and DETR models...")
        print("Please use: python experiments/compare_models.py")
    
    elif args.command == 'visualize':
        print("Generating visualizations...")
        print("Please use visualization functions in utils/visualization.py")


if __name__ == '__main__':
    main()

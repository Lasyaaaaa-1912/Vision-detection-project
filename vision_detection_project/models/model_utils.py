"""
Model utilities for object detection.

Provides functions for model info, FLOPs, parameter counting, etc.
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Count model parameters.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with total, trainable, and non-trainable parameters
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': non_trainable_params
    }


def get_model_size_mb(model: nn.Module) -> float:
    """
    Get model size in megabytes.
    
    Args:
        model: PyTorch model
        
    Returns:
        Model size in MB
    """
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / 1024 / 1024
    return size_mb


def model_summary(model: nn.Module, model_name: str = "Model"):
    """
    Print model summary.
    
    Args:
        model: PyTorch model
        model_name: Name of the model
    """
    params = count_parameters(model)
    size_mb = get_model_size_mb(model)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"{model_name} Summary:")
    logger.info(f"{'='*60}")
    logger.info(f"Total Parameters:       {params['total']:,}")
    logger.info(f"Trainable Parameters:   {params['trainable']:,}")
    logger.info(f"Non-trainable Parameters: {params['non_trainable']:,}")
    logger.info(f"Model Size:             {size_mb:.2f} MB")
    logger.info(f"{'='*60}\n")


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_map: float,
    save_path: str,
    **kwargs
):
    """
    Save model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        epoch: Current epoch
        best_map: Best mAP achieved
        save_path: Path to save checkpoint
        **kwargs: Additional items to save
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_map': best_map,
        **kwargs
    }
    
    torch.save(checkpoint, save_path)
    logger.info(f"Saved checkpoint to {save_path}")


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer = None,
    device: str = 'cuda'
) -> Tuple[nn.Module, torch.optim.Optimizer, int, float]:
    """
    Load model checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load weights into
        optimizer: Optimizer to load state into (optional)
        device: Device to load model to
        
    Returns:
        Tuple of (model, optimizer, epoch, best_map)
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    epoch = checkpoint.get('epoch', 0)
    best_map = checkpoint.get('best_map', 0.0)
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    logger.info(f"Loaded checkpoint from {checkpoint_path}")
    logger.info(f"  Epoch: {epoch}, Best mAP: {best_map:.4f}")
    
    return model, optimizer, epoch, best_map


def freeze_layers(model: nn.Module, freeze_backbone: bool = True):
    """
    Freeze model layers.
    
    Args:
        model: PyTorch model
        freeze_backbone: Whether to freeze backbone layers
    """
    if freeze_backbone:
        # Freeze backbone (common pattern for detection models)
        for name, param in model.named_parameters():
            if 'backbone' in name.lower():
                param.requires_grad = False
                logger.info(f"Frozen layer: {name}")


if __name__ == "__main__":
    # Example usage
    model = torch.nn.Linear(100, 10)
    
    params = count_parameters(model)
    print(f"Parameters: {params}")
    
    size = get_model_size_mb(model)
    print(f"Model size: {size:.2f} MB")

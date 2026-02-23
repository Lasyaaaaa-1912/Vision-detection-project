"""
Training script for DETR (DEtection TRansformer).

Implements full training loop with mixed precision, learning rate scheduling,
early stopping, and comprehensive logging.
"""

import argparse
import yaml
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
import sys
from pathlib import Path
from tqdm import tqdm
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import setup_logger, load_yaml_config, TensorBoardLogger, MetricLogger, get_timestamp
from data import VOCCOCODataset, DetectionAugmentation, collate_fn_detr
from models import create_detr_model, model_summary, save_checkpoint, count_parameters
from torch.utils.data import DataLoader


def train_one_epoch(
    model,
    optimizer,
    data_loader,
    device,
    epoch,
    scaler=None,
    logger=None,
    tb_logger=None
):
    """
    Train for one epoch.
    
    Args:
        model: DETR model
        optimizer: Optimizer
        data_loader: Training data loader
        device: Device
        epoch: Current epoch
        scaler: GradScaler for mixed precision
        logger: Python logger
        tb_logger: TensorBoard logger
        
    Returns:
        Average loss for the epoch
    """
    model.train()
    metric_logger = MetricLogger()
    
    pbar = tqdm(data_loader, desc=f'Epoch {epoch}')
    
    for batch_idx, (images, targets) in enumerate(pbar):
        images = images.to(device)
        
        # Prepare targets for DETR
        targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v 
                   for k, v in t.items()} for t in targets]
        
        # Forward pass
        if scaler is not None:
            with autocast():
                outputs = model.forward(images, targets)
                loss = outputs.loss
        else:
            outputs = model.forward(images, targets)
            loss = outputs.loss
        
        # Backward pass
        optimizer.zero_grad()
        
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        
        # Update metrics
        metric_logger.update(loss=loss.item())
        
        # Update progress bar
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # Log to TensorBoard
        if tb_logger is not None and batch_idx % 10 == 0:
            global_step = epoch * len(data_loader) + batch_idx
            tb_logger.log_scalar('train/batch_loss', loss.item(), global_step)
    
    avg_loss = metric_logger.get_avg('loss')
    
    if logger is not None:
        logger.info(f'Epoch {epoch} - Train Loss: {avg_loss:.4f}')
    
    if tb_logger is not None:
        tb_logger.log_scalar('train/epoch_loss', avg_loss, epoch)
    
    return avg_loss


def validate(
    model,
    data_loader,
    device,
    epoch,
    logger=None,
    tb_logger=None
):
    """
    Validate the model.
    
    Args:
        model: DETR model
        data_loader: Validation data loader
        device: Device
        epoch: Current epoch
        logger: Python logger
        tb_logger: TensorBoard logger
        
    Returns:
        Average validation loss
    """
    model.eval()
    metric_logger = MetricLogger()
    
    with torch.no_grad():
        for images, targets in tqdm(data_loader, desc='Validation'):
            images = images.to(device)
            targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v 
                       for k, v in t.items()} for t in targets]
            
            outputs = model.forward(images, targets)
            loss = outputs.loss
            
            metric_logger.update(loss=loss.item())
    
    avg_loss = metric_logger.get_avg('loss')
    
    if logger is not None:
        logger.info(f'Epoch {epoch} - Val Loss: {avg_loss:.4f}')
    
    if tb_logger is not None:
        tb_logger.log_scalar('val/epoch_loss', avg_loss, epoch)
    
    return avg_loss


def train_detr(
    config_path: str,
    data_percent: float = 1.0,
    save_dir: str = 'results/checkpoints/detr',
    resume: str = None,
    device: str = 'cuda'
):
    """
    Train DETR model.
    
    Args:
        config_path: Path to configuration file
        data_percent: Percentage of training data to use
        save_dir: Directory to save checkpoints
        resume: Path to checkpoint to resume from
        device: Device to use
    """
    # Create save directory
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logger
    logger = setup_logger('detr_train', log_file=str(save_dir / 'train.log'))
    logger.info("Starting DETR training...")
    
    # Load config
    config = load_yaml_config(config_path)
    logger.info(f"Loaded config from {config_path}")
    
    # Setup TensorBoard
    tb_logger = TensorBoardLogger(log_dir=str(save_dir / 'tensorboard'))
    
    # Create model
    logger.info("Creating DETR model...")
    model = create_detr_model(config)
    params = count_parameters(model.model)
    logger.info(f"Model parameters: {params['total']:,}")
    
    model.model.to(device)
    
    # Create datasets
    logger.info("Creating datasets...")
    aug = DetectionAugmentation()
    train_transform = aug.get_detr_transforms(is_train=True, img_size=(800, 800))
    val_transform = aug.get_detr_transforms(is_train=False, img_size=(800, 800))
    
    train_dataset = VOCCOCODataset(
        root_dir=config['dataset']['train_path'].replace('/JPEGImages', ''),
        imageset_file=f"{config['dataset']['imagesets_path']}/train.txt",
        transform=train_transform,
        data_percentage=data_percent,
        seed=config.get('seed', 42)
    )
    
    val_dataset = VOCCOCODataset(
        root_dir=config['dataset']['val_path'].replace('/JPEGImages', ''),
        imageset_file=f"{config['dataset']['imagesets_path']}/val.txt",
        transform=val_transform,
        seed=config.get('seed', 42)
    )
    
    logger.info(f"Train dataset: {len(train_dataset)} images ({data_percent*100:.0f}% of data)")
    logger.info(f"Val dataset: {len(val_dataset)} images")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['train']['batch_size'],
        shuffle=True,
        num_workers=config['train']['workers'],
        collate_fn=collate_fn_detr,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['val']['batch_size'],
        shuffle=False,
        num_workers=config['train']['workers'],
        collate_fn=collate_fn_detr,
        pin_memory=True
    )
    
    # Create optimizer
    param_dicts = [
        {"params": [p for n, p in model.model.named_parameters() if "backbone" not in n and p.requires_grad]},
        {
            "params": [p for n, p in model.model.named_parameters() if "backbone" in n and p.requires_grad],
            "lr": config['train'].get('lr_backbone', 1e-5),
        },
    ]
    
    optimizer = torch.optim.AdamW(
        param_dicts,
        lr=config['train']['lr'],
        weight_decay=config['train']['weight_decay']
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=config['train'].get('lr_drop', 100),
        gamma=config['train'].get('lr_drop_factor', 0.1)
    )
    
    # Mixed precision scaler
    scaler = GradScaler() if config.get('mixed_precision', True) and device == 'cuda' else None
    
    # Training loop
    epochs = config['train']['epochs']
    best_val_loss = float('inf')
    patience_counter = 0
    patience = config['train'].get('patience', 30)
    
    logger.info("Starting training loop...")
    
    for epoch in range(1, epochs + 1):
        # Train
        train_loss = train_one_epoch(
            model.model,
            optimizer,
            train_loader,
            device,
            epoch,
            scaler=scaler,
            logger=logger,
            tb_logger=tb_logger
        )
        
        # Validate
        val_loss = validate(
            model.model,
            val_loader,
            device,
            epoch,
            logger=logger,
            tb_logger=tb_logger
        )
        
        # Update scheduler
        scheduler.step()
        
        # Save checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            save_checkpoint(
                model.model,
                optimizer,
                epoch,
                best_val_loss,
                str(save_dir / 'best.pt'),
                scheduler=scheduler.state_dict()
            )
            logger.info(f"✓ Saved best model (val_loss: {val_loss:.4f})")
        else:
            patience_counter += 1
        
        # Regular checkpoint
        if epoch % config['train'].get('save_period', 10) == 0:
            save_checkpoint(
                model.model,
                optimizer,
                epoch,
                best_val_loss,
                str(save_dir / f'epoch_{epoch}.pt'),
                scheduler=scheduler.state_dict()
            )
        
        # Early stopping
        if patience_counter >= patience:
            logger.info(f"Early stopping triggered after {epoch} epochs")
            break
    
    logger.info("Training completed!")
    tb_logger.close()


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Train DETR on VOC dataset')
    parser.add_argument('--config', type=str, default='configs/detr_voc.yaml',
                        help='Path to config file')
    parser.add_argument('--data-percent', type=float, default=1.0,
                        help='Percentage of training data to use')
    parser.add_argument('--save-dir', type=str, default='results/checkpoints/detr',
                        help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')
    
    args = parser.parse_args()
    
    train_detr(
        config_path=args.config,
        data_percent=args.data_percent,
        save_dir=args.save_dir,
        resume=args.resume,
        device=args.device
    )


if __name__ == '__main__':
    main()

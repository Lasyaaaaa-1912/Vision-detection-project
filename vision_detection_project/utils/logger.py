"""
Logging utilities for training and evaluation.

Provides structured logging with file and console output, plus TensorBoard integration.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime
import torch
from torch.utils.tensorboard import SummaryWriter


def setup_logger(
    name: str = "vision_detection",
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    console: bool = True
) -> logging.Logger:
    """
    Set up logger with file and console handlers.
    
    Args:
        name: Logger name
        log_file: Path to log file (optional)
        level: Logging level
        console: Whether to log to console
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # File handler
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


class TensorBoardLogger:
    """Wrapper for TensorBoard logging."""
    
    def __init__(self, log_dir: str, enabled: bool = True):
        """
        Initialize TensorBoard logger.
        
        Args:
            log_dir: Directory for TensorBoard logs
            enabled: Whether logging is enabled
        """
        self.enabled = enabled
        
        if self.enabled:
            log_path = Path(log_dir)
            log_path.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(log_dir=str(log_path))
        else:
            self.writer = None
    
    def log_scalar(self, tag: str, value: float, step: int):
        """Log a scalar value."""
        if self.enabled and self.writer is not None:
            self.writer.add_scalar(tag, value, step)
    
    def log_scalars(self, main_tag: str, tag_scalar_dict: dict, step: int):
        """Log multiple scalars."""
        if self.enabled and self.writer is not None:
            self.writer.add_scalars(main_tag, tag_scalar_dict, step)
    
    def log_image(self, tag: str, image: torch.Tensor, step: int):
        """Log an image."""
        if self.enabled and self.writer is not None:
            self.writer.add_image(tag, image, step)
    
    def log_images(self, tag: str, images: torch.Tensor, step: int):
        """Log multiple images."""
        if self.enabled and self.writer is not None:
            self.writer.add_images(tag, images, step)
    
    def log_histogram(self, tag: str, values: torch.Tensor, step: int):
        """Log a histogram."""
        if self.enabled and self.writer is not None:
            self.writer.add_histogram(tag, values, step)
    
    def log_text(self, tag: str, text: str, step: int):
        """Log text."""
        if self.enabled and self.writer is not None:
            self.writer.add_text(tag, text, step)
    
    def log_graph(self, model: torch.nn.Module, input_tensor: torch.Tensor):
        """Log model graph."""
        if self.enabled and self.writer is not None:
            self.writer.add_graph(model, input_tensor)
    
    def close(self):
        """Close the writer."""
        if self.enabled and self.writer is not None:
            self.writer.close()


class MetricLogger:
    """Logger for tracking metrics during training."""
    
    def __init__(self):
        """Initialize metric logger."""
        self.metrics = {}
        self.history = {}
    
    def update(self, **kwargs):
        """Update metrics."""
        for key, value in kwargs.items():
            if key not in self.metrics:
                self.metrics[key] = []
                self.history[key] = []
            
            self.metrics[key].append(value)
            self.history[key].append(value)
    
    def reset(self):
        """Reset current epoch metrics (but keep history)."""
        self.metrics = {key: [] for key in self.metrics.keys()}
    
    def get_avg(self, key: str) -> float:
        """Get average value for a metric."""
        if key not in self.metrics or len(self.metrics[key]) == 0:
            return 0.0
        return sum(self.metrics[key]) / len(self.metrics[key])
    
    def get_latest(self, key: str) -> float:
        """Get latest value for a metric."""
        if key not in self.metrics or len(self.metrics[key]) == 0:
            return 0.0
        return self.metrics[key][-1]
    
    def get_history(self, key: str) -> list:
        """Get full history for a metric."""
        return self.history.get(key, [])
    
    def log_summary(self, logger: logging.Logger, prefix: str = ""):
        """Log summary of all metrics."""
        summary = []
        for key in sorted(self.metrics.keys()):
            avg_val = self.get_avg(key)
            summary.append(f"{key}: {avg_val:.4f}")
        
        logger.info(f"{prefix}{', '.join(summary)}")


def get_timestamp() -> str:
    """Get current timestamp as string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


if __name__ == "__main__":
    # Example usage
    logger = setup_logger(
        name="test",
        log_file="results/logs/test.log",
        level=logging.INFO
    )
    
    logger.info("This is an info message")
    logger.warning("This is a warning")
    logger.error("This is an error")
    
    # TensorBoard logger
    tb_logger = TensorBoardLogger(log_dir="results/logs/tensorboard")
    tb_logger.log_scalar("test/loss", 0.5, step=0)
    tb_logger.close()

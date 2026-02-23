"""
Configuration management utilities.

Handles loading and validation of YAML configuration files.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    """
    Load a YAML configuration file.
    
    Args:
        config_path: Path to YAML file
        
    Returns:
        Configuration dictionary
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded config from {config_path}")
    return config


def save_yaml_config(config: Dict[str, Any], save_path: str):
    """
    Save a configuration dictionary to YAML file.
    
    Args:
        config: Configuration dictionary
        save_path: Path to save YAML file
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    logger.info(f"Saved config to {save_path}")


def merge_configs(base_config: Dict, override_config: Dict) -> Dict:
    """
    Merge two configuration dictionaries recursively.
    Values in override_config take precedence.
    
    Args:
        base_config: Base configuration
        override_config: Override configuration
        
    Returns:
        Merged configuration
    """
    merged = base_config.copy()
    
    for key, value in override_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
    
    return merged


@dataclass
class DatasetConfig:
    """Dataset configuration."""
    train_path: str
    val_path: str
    test_path: str
    ann_path: str
    imagesets_path: str


@dataclass
class ModelConfig:
    """Model configuration."""
    name: str
    pretrained: bool = True
    freeze_backbone: bool = False


@dataclass
class TrainConfig:
    """Training configuration."""
    epochs: int = 100
    batch_size: int = 16
    img_size: int = 640
    workers: int = 4
    optimizer: str = "Adam"
    lr0: float = 0.001
    lrf: float = 0.01
    weight_decay: float = 0.0005
    scheduler: str = "cosine"
    warmup_epochs: int = 3
    patience: int = 20
    save_period: int = 10
    save_best: bool = True


@dataclass
class Config:
    """Complete configuration."""
    dataset: DatasetConfig
    model: ModelConfig
    train: TrainConfig
    device: str = "cuda"
    mixed_precision: bool = True
    seed: int = 42
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        """Create Config from dictionary."""
        dataset = DatasetConfig(**config_dict.get('dataset', {}))
        model = ModelConfig(**config_dict.get('model', {}))
        train = TrainConfig(**config_dict.get('train', {}))
        
        return cls(
            dataset=dataset,
            model=model,
            train=train,
            device=config_dict.get('device', 'cuda'),
            mixed_precision=config_dict.get('mixed_precision', True),
            seed=config_dict.get('seed', 42)
        )
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'Config':
        """Load Config from YAML file."""
        config_dict = load_yaml_config(yaml_path)
        return cls.from_dict(config_dict)


if __name__ == "__main__":
    # Example usage
    config = Config.from_yaml("configs/yolov5_voc.yaml")
    print(f"Loaded config: {config.model.name}")
    print(f"Training epochs: {config.train.epochs}")
    print(f"Batch size: {config.train.batch_size}")

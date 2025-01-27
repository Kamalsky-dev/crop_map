from dataclasses import dataclass
from typing import Optional
from pathlib import Path
import yaml

@dataclass
class ModelConfig:
    """Configuration for DualStream model architecture."""
    
    # Input/Output dimensions
    s1_channels: int = 3  # VV, VH, ratio
    s2_channels: int = 14  # S2 bands + time delta
    output_channels: int = 13  # S2 bands
    
    # Architecture parameters
    hidden_dim: int = 256
    min_temporal_context: int = 6
    
    # Training parameters
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    num_epochs: int = 100
    
    # Optimizer settings
    beta1: float = 0.9
    beta2: float = 0.999
    
    # Learning rate scheduler
    scheduler_patience: int = 10
    scheduler_factor: float = 0.5
    min_lr: float = 1e-6
    
    # Loss weights
    l1_weight: float = 1.0
    ssim_weight: float = 1.0
    perceptual_weight: float = 0.1
    
    # Hardware
    device: str = "cuda"
    num_workers: int = 4
    
    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_frequency: int = 5
    
    # Debugging
    debug: bool = False
    
    @classmethod
    def from_yaml(cls, yaml_path: Path) -> 'ModelConfig':
        """Load configuration from YAML file."""
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict)
    
    def save_yaml(self, yaml_path: Path) -> None:
        """Save configuration to YAML file."""
        with open(yaml_path, 'w') as f:
            yaml.safe_dump(self.__dict__, f)
    
    def update(self, **kwargs) -> None:
        """Update configuration parameters."""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Invalid config parameter: {key}")

@dataclass
class TrainingConfig:
    """Configuration for training process."""
    
    # Data paths
    train_json_path: Path
    val_json_path: Optional[Path] = None
    
    # Data processing
    patch_size: int = 128
    stride: int = 64
    augmentation: bool = True
    
    # Logging
    log_dir: str = "logs"
    log_frequency: int = 100
    
    # Validation
    val_frequency: int = 1
    save_predictions: bool = True
    max_saved_samples: int = 10
    
    @classmethod
    def from_yaml(cls, yaml_path: Path) -> 'TrainingConfig':
        """Load configuration from YAML file."""
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
            # Convert string paths to Path objects
            for key in ['train_json_path', 'val_json_path']:
                if config_dict.get(key):
                    config_dict[key] = Path(config_dict[key])
        return cls(**config_dict)
    
    def save_yaml(self, yaml_path: Path) -> None:
        """Save configuration to YAML file."""
        config_dict = self.__dict__.copy()
        # Convert Path objects to strings for YAML
        for key in ['train_json_path', 'val_json_path']:
            if config_dict.get(key):
                config_dict[key] = str(config_dict[key])
        with open(yaml_path, 'w') as f:
            yaml.safe_dump(config_dict, f)
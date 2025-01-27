import logging
import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import yaml
import argparse
import warnings
import rasterio
# Add src to Python path for imports
project_root = Path(__file__).parent
src_path = str(project_root / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from src.models.config import ModelConfig, TrainingConfig
from src.satellite_dataset import (
    SatelliteDataset,
    DEFAULT_PATCH_SIZE,
    DEFAULT_STRIDE,
    DEFAULT_PREFETCH_SIZE,
    DEFAULT_CACHE_MEMORY_MB,
    DEFAULT_PREFETCH_THREADS
)
from src.training.trainer import DualStreamTrainer
# Suppress rasterio warnings
logging.getLogger('rasterio').setLevel(logging.ERROR)
warnings.filterwarnings('ignore', category=rasterio.errors.NotGeoreferencedWarning)
# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train Dual-Stream Network')
    parser.add_argument(
        '--config-dir',
        type=str,
        default='config',
        help='Directory containing config files'
    )
    parser.add_argument(
        '--model-config',
        type=str,
        default='model_config.yaml',
        help='Model configuration file'
    )
    parser.add_argument(
        '--train-config',
        type=str,
        default='training_config.yaml',
        help='Training configuration file'
    )
    parser.add_argument(
        '--run-name',
        type=str,
        default=None,
        help='Custom name for this training run'
    )
    return parser.parse_args()

def setup_datasets(config: TrainingConfig) -> tuple[DataLoader, DataLoader]:
    """Initialize datasets and create data loaders.
    
    Args:
        config: Training configuration
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    logger.info("Initializing datasets...")
    
    # Create training dataset
    train_dataset = SatelliteDataset(
        json_path=str(config.train_json_path),
        patch_size=config.patch_size,
        stride=config.stride,
        split="train",
        prefetch_size=DEFAULT_PREFETCH_SIZE,
        max_cache_memory_mb=DEFAULT_CACHE_MEMORY_MB,
        max_prefetch_threads=DEFAULT_PREFETCH_THREADS,
        dataset_name="train"
    )
    
    # Create validation dataset
    val_json_path = config.val_json_path or config.train_json_path
    val_dataset = SatelliteDataset(
        json_path=str(val_json_path),
        patch_size=config.patch_size,
        stride=config.stride,
        split="test",  # Use test split for validation
        prefetch_size=DEFAULT_PREFETCH_SIZE,
        max_cache_memory_mb=DEFAULT_CACHE_MEMORY_MB,
        max_prefetch_threads=DEFAULT_PREFETCH_THREADS,
        dataset_name="validation"
    )
    
    logger.info(f"Created datasets - Train: {len(train_dataset)} patches, "
                f"Validation: {len(val_dataset)} patches")
    
    # Create data loaders with updated settings
    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        multiprocessing_context='spawn',  # Use spawn context for Windows
        worker_init_fn=train_dataset.worker_init_fn,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=2,  # Added some workers for validation
        pin_memory=True,
        persistent_workers=True,
        multiprocessing_context='spawn',  # Use spawn context for Windows
        worker_init_fn=val_dataset.worker_init_fn
    )
    
    return train_loader, val_loader

def load_configs(args) -> tuple[ModelConfig, TrainingConfig]:
    """Load model and training configurations.
    
    Args:
        args: Command line arguments
        
    Returns:
        Tuple of (model_config, training_config)
    """
    config_dir = Path(args.config_dir)
    
    # Load model config
    model_config_path = config_dir / args.model_config
    model_config = ModelConfig.from_yaml(model_config_path)
    
    # Load training config
    train_config_path = config_dir / args.train_config
    training_config = TrainingConfig.from_yaml(train_config_path)
    
    logger.info("Loaded configurations successfully")
    return model_config, training_config

def validate_cuda():
    """Validate CUDA availability and print device info."""
    if not torch.cuda.is_available():
        logger.warning("CUDA is not available! Training will be slow.")
        return
    
    device_count = torch.cuda.device_count()
    current_device = torch.cuda.current_device()
    device_name = torch.cuda.get_device_name(current_device)
    
    logger.info(f"Using CUDA - Found {device_count} device(s)")
    logger.info(f"Current device {current_device}: {device_name}")

def main():
    """Main training script."""
    # Parse arguments
    args = parse_args()
    
    try:
        # Validate CUDA
        validate_cuda()
        
        # Load configurations
        model_config, training_config = load_configs(args)
        
        # Update configs with CLI arguments if provided
        if args.run_name:
            model_config.run_name = args.run_name
        
        # Setup datasets and data loaders
        train_loader, val_loader = setup_datasets(training_config)
        
        # Initialize trainer
        trainer = DualStreamTrainer(
            model_config=model_config,
            training_config=training_config,
            run_name=args.run_name
        )
        
        # Start training
        logger.info("Starting training...")
        trainer.train(
            train_loader=train_loader,
            val_loader=val_loader
        )
        
        logger.info("Training completed successfully")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()
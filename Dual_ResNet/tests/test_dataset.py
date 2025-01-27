import logging
import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from satellite_dataset import SatelliteDataset
logging.getLogger('rasterio').setLevel(logging.ERROR)  
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def validate_pipeline():
    """Validate the complete data processing pipeline."""
    
    # 1. Initialize Dataset
    logger.info("Initializing dataset...")
    dataset = SatelliteDataset(
        json_path=r"E:\crop_map\Dual_ResNet\dataset.json",
        patch_size=128,
        stride=64,
        split="test",  # Using test split for validation
        dataset_name="pipeline_validation"
    )
    logger.info(f"Dataset initialized with {len(dataset)} patches")
    
    # 2. Create DataLoader
    logger.info("Creating DataLoader...")
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,  # No shuffle for validation
        num_workers=0,  # Single worker for demonstration
        worker_init_fn=dataset.worker_init_fn 
    )
    
    # 3. Get and validate a batch
    logger.info("Loading first batch...")
    batch = next(iter(loader))
    
    # Print batch information
    logger.info("\nBatch contents:")
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            logger.info(f"{key}: shape={value.shape}, dtype={value.dtype}")
            logger.info(f"    value range: [{value.min():.3f}, {value.max():.3f}]")
        else:
            logger.info(f"{key}: {value}")
    
    # 4. Visualize the batch
    visualize_batch(batch)

def visualize_batch(batch):
    """Visualize a batch of data."""
    save_dir = Path("pipeline_validation_output")
    save_dir.mkdir(exist_ok=True)
    
    # Get batch components
    s1_input = batch['s1_input'].numpy()
    s2_label = batch['s2_label'].numpy()
    temporal_context = batch['temporal_context'].numpy()
    
    for idx in range(len(s1_input)):
        fig = plt.figure(figsize=(15, 10))
        
        # 1. Plot S1 input (VV, VH bands)
        plt.subplot(2, 3, 1)
        plt.imshow(s1_input[idx, 0], cmap='gray')  # VV band
        plt.title(f'S1 Input - VV Band\nSample {idx}')
        plt.colorbar()
        
        plt.subplot(2, 3, 2)
        plt.imshow(s1_input[idx, 1], cmap='gray')  # VH band
        plt.title('S1 Input - VH Band')
        plt.colorbar()
        
        # 2. Plot S2 label (RGB composite)
        plt.subplot(2, 3, 3)
        rgb_idx = [3, 2, 1]  # Assuming bands 4,3,2 are R,G,B
        rgb = s2_label[idx, rgb_idx]
        rgb = np.moveaxis(rgb, 0, -1)  # [C,H,W] to [H,W,C]
        rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min())  # Normalize for display
        plt.imshow(rgb)
        plt.title('S2 Label (RGB)')
        
        # 3. Plot temporal context
        for t in range(min(3, temporal_context.shape[1])):
            plt.subplot(2, 3, 4+t)
            # Show RGB from temporal context (excluding time channel)
            temp_rgb = temporal_context[idx, t, rgb_idx]
            temp_rgb = np.moveaxis(temp_rgb, 0, -1)
            temp_rgb = (temp_rgb - temp_rgb.min()) / (temp_rgb.max() - temp_rgb.min())
            plt.imshow(temp_rgb)
            time_delta = temporal_context[idx, t, -1, 0, 0]  # Get time delta from last channel
            plt.title(f'Temporal t{t}\nΔt = {time_delta:.1f} days')
        
        plt.tight_layout()
        plt.savefig(save_dir / f'sample_{idx}_validation.png')
        plt.close()
    
    logger.info(f"\nSaved visualizations to {save_dir}")

if __name__ == "__main__":
    validate_pipeline()
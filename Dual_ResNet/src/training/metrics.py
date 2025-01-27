import torch
import torch.nn.functional as F
from typing import Dict, Optional
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import kornia.metrics as kmetrics

def calculate_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: Optional[torch.Tensor] = None
) -> Dict[str, float]:
    """
    Calculate multiple evaluation metrics.
    
    Args:
        predictions: Predicted images [B, C, H, W]
        targets: Target images [B, C, H, W]
        mask: Optional mask for valid pixels [B, 1, H, W]
        
    Returns:
        Dictionary of metric names and values
    """
    metrics = {}
    
    # Move tensors to CPU and convert to numpy
    pred_np = predictions.detach().cpu().numpy()
    target_np = targets.detach().cpu().numpy()
    
    # Reshape from [B, C, H, W] to [B*C*H*W]
    pred_np = pred_np.reshape(-1)
    target_np = target_np.reshape(-1)
    
    if mask is not None:
        mask_np = mask.detach().cpu().numpy()
        valid_pixels = mask_np.reshape(-1) > 0
        pred_np = pred_np[valid_pixels]
        target_np = target_np[valid_pixels]
    
    # Basic metrics
    metrics['mae'] = mean_absolute_error(target_np, pred_np)
    metrics['mse'] = mean_squared_error(target_np, pred_np)
    metrics['rmse'] = np.sqrt(metrics['mse'])
    
    # Normalized metrics
    metrics['nrmse'] = metrics['rmse'] / (target_np.max() - target_np.min())
    
    # Image quality metrics (using kornia)
    with torch.no_grad():
        metrics['psnr'] = kmetrics.psnr(
            predictions,
            targets,
            max_val=predictions.max()
        ).item()
        
        metrics['ssim'] = kmetrics.ssim(
            predictions,
            targets,
            window_size=11
        ).mean().item()

    return metrics

def calculate_band_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: Optional[torch.Tensor] = None
) -> Dict[str, Dict[str, float]]:
    """
    Calculate metrics for each spectral band separately.
    
    Args:
        predictions: Predicted images [B, C, H, W]
        targets: Target images [B, C, H, W]
        mask: Optional mask for valid pixels [B, 1, H, W]
        
    Returns:
        Nested dictionary of metrics per band
    """
    band_metrics = {}
    
    for i in range(predictions.size(1)):
        band_pred = predictions[:, i:i+1]
        band_target = targets[:, i:i+1]
        
        band_metrics[f'band_{i}'] = calculate_metrics(
            band_pred,
            band_target,
            mask
        )
    
    # Calculate mean across bands
    mean_metrics = {}
    for metric in band_metrics['band_0'].keys():
        values = [bm[metric] for bm in band_metrics.values()]
        mean_metrics[metric] = np.mean(values)
    
    band_metrics['mean'] = mean_metrics
    
    return band_metrics

class MetricTracker:
    """Track and aggregate metrics during training."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.metrics = {}
        self.counts = {}
    
    def update(self, metrics: Dict[str, float], count: int = 1):
        """Update running metrics.
        
        Args:
            metrics: Dictionary of metric values
            count: Number of samples in this update
        """
        for key, value in metrics.items():
            if key not in self.metrics:
                self.metrics[key] = 0
                self.counts[key] = 0
            self.metrics[key] += value * count
            self.counts[key] += count
    
    def get_means(self) -> Dict[str, float]:
        """Get mean values for all tracked metrics."""
        return {
            key: self.metrics[key] / self.counts[key]
            for key in self.metrics
        }
    
    def summary(self) -> str:
        """Get formatted summary of current metrics."""
        means = self.get_means()
        return " | ".join(
            f"{key}: {value:.4f}"
            for key, value in means.items()
        )
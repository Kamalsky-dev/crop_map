import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict
import kornia.losses

class DualStreamLoss(nn.Module):
    """Combined loss function for dual stream network.
    
    Combines L1 loss, SSIM loss, and perceptual loss with configurable weights.
    """
    
    def __init__(
        self,
        l1_weight: float = 1.0,
        ssim_weight: float = 1.0,
        perceptual_weight: float = 0.1,
        device: str = "cuda"
    ):
        super().__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.perceptual_weight = perceptual_weight
        
        # Initialize loss components
        self.l1_loss = nn.L1Loss()
        self.ssim_loss = kornia.losses.SSIMLoss(window_size=11)
        self.perceptual_loss = kornia.losses.PSNRLoss(max_val=1.0)
        
        self.to(device)
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        return_components: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Calculate combined loss.
        
        Args:
            predictions: Predicted images [B, C, H, W]
            targets: Target images [B, C, H, W]
            return_components: If True, return individual loss components
            
        Returns:
            If return_components is True, returns dict with all loss components
            Otherwise, returns total weighted loss
        """
        # Calculate individual losses
        l1 = self.l1_loss(predictions, targets)
        ssim = self.ssim_loss(predictions, targets)
        perceptual = -self.perceptual_loss(predictions, targets)  # Negative because PSNR is a quality metric
        
        # Combine losses
        total_loss = (
            self.l1_weight * l1 +
            self.ssim_weight * ssim +
            self.perceptual_weight * perceptual
        )
        
        if return_components:
            return {
                'total': total_loss,
                'l1': l1,
                'ssim': ssim,
                'perceptual': perceptual
            }
        
        return total_loss

class BandwiseLoss(nn.Module):
    """Calculate losses separately for each spectral band."""
    
    def __init__(self, base_criterion: nn.Module):
        super().__init__()
        self.base_criterion = base_criterion
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Calculate per-band losses.
        
        Args:
            predictions: Predicted images [B, C, H, W]
            targets: Target images [B, C, H, W]
            
        Returns:
            Dictionary mapping band indices to loss values
        """
        band_losses = {}
        
        for i in range(predictions.size(1)):
            band_loss = self.base_criterion(
                predictions[:, i:i+1],
                targets[:, i:i+1]
            )
            band_losses[f'band_{i}'] = band_loss
        
        # Add mean loss
        band_losses['mean'] = torch.mean(torch.stack(list(band_losses.values())))
        
        return band_losses
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .blocks import UpBlock

class UNetDecoder(nn.Module):
    """UNet-style decoder with progressive upsampling."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int = 13,  # Default to 13 for S2 bands
        debug: bool = False
    ):
        super().__init__()
        self.debug = debug
        
        # Calculate intermediate channel sizes
        c1 = in_channels
        c2 = in_channels // 2
        c3 = in_channels // 4
        c4 = in_channels // 8
        
        # Upsampling path
        self.up1 = UpBlock(c1, c2)
        self.up2 = UpBlock(c2, c3)
        self.up3 = UpBlock(c3, c4)
        self.up4 = UpBlock(c4, c4)
        
        # Final convolution and activation
        self.final_conv = nn.Conv2d(c4, out_channels, 1)
        self.activation = nn.Sigmoid()
    
    def _print_debug(self, name: str, tensor: torch.Tensor) -> None:
        """Print debug information if debug mode is enabled."""
        if self.debug:
            print(f"Decoder {name} shape: {tensor.shape}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through decoder.
        
        Args:
            x: Input tensor of shape [B, C, H, W]
            
        Returns:
            Output tensor of shape [B, out_channels, H*16, W*16]
        """
        self._print_debug("Input", x)
        
        # Progressive upsampling
        x = self.up1(x)
        self._print_debug("After up1", x)
        
        x = self.up2(x)
        self._print_debug("After up2", x)
        
        x = self.up3(x)
        self._print_debug("After up3", x)
        
        x = self.up4(x)
        self._print_debug("After up4", x)
        
        # Final processing
        x = self.final_conv(x)
        self._print_debug("After final conv", x)
        
        x = self.activation(x)
        self._print_debug("Final output", x)
        
        return x
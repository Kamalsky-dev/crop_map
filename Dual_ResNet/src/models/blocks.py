import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class ResBlock(nn.Module):
    """Residual block with optional debugging capabilities."""
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        stride: int = 1, 
        debug: bool = False
    ):
        super().__init__()
        self.debug = debug
        
        # Main convolution path
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Skip connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def _print_debug(self, name: str, tensor: torch.Tensor) -> None:
        """Print debug information if debug mode is enabled."""
        if self.debug:
            print(f"ResBlock {name} shape: {tensor.shape}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through residual block."""
        self._print_debug("Input", x)
        
        # Main path
        out = F.relu(self.bn1(self.conv1(x)))
        self._print_debug("After conv1", out)
        
        out = self.bn2(self.conv2(out))
        self._print_debug("After conv2", out)
        
        # Skip connection and final activation
        out += self.shortcut(x)
        out = F.relu(out)
        
        self._print_debug("Output", out)
        return out

class UpBlock(nn.Module):
    """Upsampling block with double convolution."""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through upsampling block."""
        return self.upsample(x)

def create_encoder_backbone(
    in_channels: int,
    hidden_dim: int,
    debug: bool = False
) -> nn.Sequential:
    """Creates a ResNet-style encoder backbone.
    
    Args:
        in_channels: Number of input channels
        hidden_dim: Number of channels in the final layer
        debug: Enable debug output
        
    Returns:
        Sequential model representing the encoder
    """
    def _make_res_layer(in_ch: int, out_ch: int, num_blocks: int, stride: int) -> nn.Sequential:
        layers = []
        layers.append(ResBlock(in_ch, out_ch, stride, debug=debug))
        for _ in range(1, num_blocks):
            layers.append(ResBlock(out_ch, out_ch, debug=debug))
        return nn.Sequential(*layers)
    
    return nn.Sequential(
        nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        _make_res_layer(64, 64, 3, stride=1),
        _make_res_layer(64, 128, 4, stride=2),
        _make_res_layer(128, 256, 6, stride=2),
        _make_res_layer(256, hidden_dim, 3, stride=1)
    )
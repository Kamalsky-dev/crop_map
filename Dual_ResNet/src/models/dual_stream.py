import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from .blocks import create_encoder_backbone
from .decoder import UNetDecoder

class DualStreamNetwork(nn.Module):
    """Dual stream network for SAR to optical image translation with temporal context.
    
    Architecture:
        - S1 (SAR) stream processes input SAR image
        - S2 (optical) stream processes temporal context
        - Temporal attention mechanism for context integration
        - Feature fusion and UNet-style decoder
    """
    
    def __init__(
        self,
        s1_channels: int = 3,  # VV, VH, ratio
        s2_channels: int = 14,  # S2 bands + time delta
        hidden_dim: int = 256,
        output_channels: int = 13,  # S2 bands
        debug: bool = False
    ):
        super().__init__()
        self.debug = debug
        
        # Encoder streams
        self.s1_encoder = create_encoder_backbone(s1_channels, hidden_dim, debug)
        self.s2_encoder = create_encoder_backbone(s2_channels, hidden_dim, debug)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((8, 8))
        attention_dim = hidden_dim * 8 * 8
        # Temporal attention mechanism
        self.temporal_attention = nn.Sequential(
            nn.Linear(attention_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Feature fusion module
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim * 2, 1),
            nn.BatchNorm2d(hidden_dim * 2),
            nn.ReLU()
        )
        
        # Decoder
        self.decoder = UNetDecoder(hidden_dim * 2, output_channels, debug)

    def _print_debug(self, name: str, tensor: torch.Tensor) -> None:
        """Print debug information if enabled."""
        if self.debug:
            print(f"DualStream {name} shape: {tensor.shape}")
    
    def forward(
        self, 
        s1_input: torch.Tensor,
        temporal_context: torch.Tensor,
        temporal_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the dual stream network.
        
        Args:
            s1_input: SAR input tensor [B, C, H, W]
            temporal_context: Temporal sequence tensor [B, T, C, H, W]
            temporal_mask: Optional boolean mask for valid temporal frames [B, T]
            
        Returns:
            tuple:
                - Output tensor [B, output_channels, H, W]
                - Attention weights [B, T]
        """
        B, T, C, H, W = temporal_context.shape
        self._print_debug("Input S1", s1_input)
        self._print_debug("Input temporal context", temporal_context)
        
        # Process SAR input
        s1_features = self.s1_encoder(s1_input)
        self._print_debug("S1 features", s1_features)
        
        # Process temporal sequence
        temporal_features = []
        attention_weights = []
        
        for t in range(T):
            # Extract and encode temporal frame
            features = self.s2_encoder(temporal_context[:, t])
            
            self._print_debug(f"Encoded features t={t}", features)
            pooled_features = self.adaptive_pool(features)
            temporal_features.append(features)
            
            # Calculate attention score
            #flat_features = features.flatten(1)
            flat_features = pooled_features.flatten(1)
            self._print_debug(f"Flattened features t={t}", flat_features)
            attention = self.temporal_attention(flat_features)
            attention_weights.append(attention)
        
        # Stack and process features
        temporal_features = torch.stack(temporal_features, dim=1)  # [B, T, hidden_dim, H', W']
        attention_weights = torch.stack(attention_weights, dim=1)  # [B, T, 1]
        
        # Apply mask if provided
        if temporal_mask is not None:
            mask = temporal_mask.float().unsqueeze(-1)  # [B, T, 1]
            attention_weights = attention_weights.masked_fill(~temporal_mask.unsqueeze(-1), float('-inf'))
        
        # Normalize attention weights
        attention_weights = F.softmax(attention_weights, dim=1)
        
        # Apply attention to features
        attention_weights = attention_weights.unsqueeze(-1).unsqueeze(-1)  # [B, T, 1, 1, 1]
        weighted_features = temporal_features * attention_weights
        temporal_features = weighted_features.sum(dim=1)  # [B, hidden_dim, H', W']
        
        self._print_debug("Temporal features", temporal_features)
        
        # Fuse features
        fused_features = torch.cat([s1_features, temporal_features], dim=1)
        fused_features = self.fusion(fused_features)
        self._print_debug("Fused features", fused_features)
        
        # Decode
        output = self.decoder(fused_features)
        self._print_debug("Output", output)
        
        # Ensure output matches input resolution
        if output.shape[-2:] != (H, W):
            output = F.interpolate(
                output, 
                size=(H, W), 
                mode='bilinear', 
                align_corners=True
            )
        
        return output, attention_weights.squeeze(-1).squeeze(-1)  # Remove spatial dimensions

    @torch.no_grad()
    def get_attention_maps(
        self,
        s1_input: torch.Tensor,
        temporal_context: torch.Tensor,
        temporal_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Get attention weights for visualization/analysis.
        
        Args:
            s1_input: SAR input tensor [B, C, H, W]
            temporal_context: Temporal sequence tensor [B, T, C, H, W]
            temporal_mask: Optional boolean mask for valid temporal frames [B, T]
            
        Returns:
            Attention weights tensor [B, T]
        """
        _, attention = self.forward(s1_input, temporal_context, temporal_mask)
        return attention
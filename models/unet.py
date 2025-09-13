# models/unet.py
"""
U-Net model implementation for coral reef ecosystem management system
Semantic segmentation for coral reef area detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional

class DoubleConv(nn.Module):
    """
    Double convolution block for U-Net architecture
    
    This block consists of two consecutive 3x3 convolutions,
    each followed by batch normalization and ReLU activation.
    """
    
    def __init__(self, in_channels: int, out_channels: int, 
                 use_batch_norm: bool = True, dropout: float = 0.0):
        """
        Initialize double convolution block
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            use_batch_norm: Whether to use batch normalization
            dropout: Dropout rate
        """
        super(DoubleConv, self).__init__()
        
        layers = []
        
        # First convolution
        layers.append(nn.Conv2d(in_channels, out_channels, 3, padding=1))
        if use_batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        
        # Second convolution
        layers.append(nn.Conv2d(out_channels, out_channels, 3, padding=1))
        if use_batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        
        self.double_conv = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        return self.double_conv(x)

class Down(nn.Module):
    """
    Downsampling block for U-Net encoder
    
    This block performs max pooling followed by double convolution.
    """
    
    def __init__(self, in_channels: int, out_channels: int, 
                 use_batch_norm: bool = True, dropout: float = 0.0):
        """
        Initialize downsampling block
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            use_batch_norm: Whether to use batch normalization
            dropout: Dropout rate
        """
        super(Down, self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, use_batch_norm, dropout)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        return self.maxpool_conv(x)

class Up(nn.Module):
    """
    Upsampling block for U-Net decoder
    
    This block performs upsampling followed by double convolution.
    """
    
    def __init__(self, in_channels: int, out_channels: int, 
                 use_batch_norm: bool = True, dropout: float = 0.0):
        """
        Initialize upsampling block
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            use_batch_norm: Whether to use batch normalization
            dropout: Dropout rate
        """
        super(Up, self).__init__()
        
        # Upsampling
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, 2, stride=2)
        
        # Double convolution
        self.conv = DoubleConv(in_channels, out_channels, use_batch_norm, dropout)
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with skip connection
        
        Args:
            x1: Input from previous layer
            x2: Skip connection from encoder
            
        Returns:
            Upsampled and convolved output
        """
        x1 = self.up(x1)
        
        # Handle size mismatch
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        # Concatenate skip connection
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class UNet(nn.Module):
    """
    U-Net model for coral reef segmentation
    
    This implementation follows the original U-Net architecture
    with encoder-decoder structure and skip connections for
    precise coral reef area segmentation.
    """
    
    def __init__(self, 
                 input_channels: int = 3,
                 num_classes: int = 2,
                 filters: List[int] = None,
                 dropout: float = 0.2,
                 use_batch_norm: bool = True,
                 activation: str = "relu"):
        """
        Initialize U-Net model
        
        Args:
            input_channels: Number of input channels
            num_classes: Number of output classes
            filters: List of filter sizes for each level
            dropout: Dropout rate
            use_batch_norm: Whether to use batch normalization
            activation: Activation function type
        """
        super(UNet, self).__init__()
        
        if filters is None:
            filters = [64, 128, 256, 512, 1024]
        
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.filters = filters
        
        # Encoder (downsampling path)
        self.inc = DoubleConv(input_channels, filters[0], use_batch_norm, dropout)
        self.down1 = Down(filters[0], filters[1], use_batch_norm, dropout)
        self.down2 = Down(filters[1], filters[2], use_batch_norm, dropout)
        self.down3 = Down(filters[2], filters[3], use_batch_norm, dropout)
        self.down4 = Down(filters[3], filters[4], use_batch_norm, dropout)
        
        # Decoder (upsampling path)
        self.up1 = Up(filters[4] + filters[3], filters[3], use_batch_norm, dropout)
        self.up2 = Up(filters[3] + filters[2], filters[2], use_batch_norm, dropout)
        self.up3 = Up(filters[2] + filters[1], filters[1], use_batch_norm, dropout)
        self.up4 = Up(filters[1] + filters[0], filters[0], use_batch_norm, dropout)
        
        # Final classification layer
        self.outc = nn.Conv2d(filters[0], num_classes, 1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, channels, height, width)
            
        Returns:
            Output tensor of shape (batch_size, num_classes, height, width)
        """
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        # Decoder with skip connections
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        
        # Final classification
        x = self.outc(x)
        
        return x
    
    def get_model_info(self) -> dict:
        """Get model information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            "model_name": "U-Net",
            "input_channels": self.input_channels,
            "num_classes": self.num_classes,
            "filters": self.filters,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "architecture": "Encoder-Decoder with Skip Connections"
        }

def test_unet():
    """Test U-Net model"""
    print("Testing U-Net model...")
    
    # Create model
    model = UNet(input_channels=3, num_classes=2)
    
    # Test input
    x = torch.randn(1, 3, 512, 512)
    
    # Forward pass
    with torch.no_grad():
        output = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Model info: {model.get_model_info()}")
    print("U-Net test completed successfully!")

if __name__ == "__main__":
    test_unet()

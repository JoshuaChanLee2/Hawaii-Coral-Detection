# models/unet_plus_plus.py
"""
UNet++ model implementation for coral reef ecosystem management system
Advanced semantic segmentation with nested skip connections
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple

class VGGBlock(nn.Module):
    """
    VGG block for UNet++ architecture
    
    This block consists of two 3x3 convolutions with batch normalization
    and ReLU activation, commonly used in VGG networks.
    """
    
    def __init__(self, in_channels: int, out_channels: int, 
                 use_batch_norm: bool = True, dropout: float = 0.0):
        """
        Initialize VGG block
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            use_batch_norm: Whether to use batch normalization
            dropout: Dropout rate
        """
        super(VGGBlock, self).__init__()
        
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
        
        self.vgg_block = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        return self.vgg_block(x)

class UNetPlusPlus(nn.Module):
    """
    UNet++ model for coral reef segmentation
    
    This implementation features nested skip connections and
    deep supervision for improved segmentation performance.
    """
    
    def __init__(self, 
                 input_channels: int = 3,
                 num_classes: int = 2,
                 filters: List[int] = None,
                 dropout: float = 0.2,
                 use_batch_norm: bool = True,
                 activation: str = "relu",
                 deep_supervision: bool = True):
        """
        Initialize UNet++ model
        
        Args:
            input_channels: Number of input channels
            num_classes: Number of output classes
            filters: List of filter sizes for each level
            dropout: Dropout rate
            use_batch_norm: Whether to use batch normalization
            activation: Activation function type
            deep_supervision: Whether to use deep supervision
        """
        super(UNetPlusPlus, self).__init__()
        
        if filters is None:
            filters = [64, 128, 256, 512, 1024]
        
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.filters = filters
        self.deep_supervision = deep_supervision
        
        # Encoder blocks
        self.enc0 = VGGBlock(input_channels, filters[0], use_batch_norm, dropout)
        self.enc1 = VGGBlock(filters[0], filters[1], use_batch_norm, dropout)
        self.enc2 = VGGBlock(filters[1], filters[2], use_batch_norm, dropout)
        self.enc3 = VGGBlock(filters[2], filters[3], use_batch_norm, dropout)
        self.enc4 = VGGBlock(filters[3], filters[4], use_batch_norm, dropout)
        
        # Pooling layers
        self.pool = nn.MaxPool2d(2)
        
        # Upsampling layers
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
        # Decoder blocks with nested skip connections
        self.dec0_1 = VGGBlock(filters[0] + filters[1], filters[0], use_batch_norm, dropout)
        
        self.dec1_1 = VGGBlock(filters[1] + filters[2], filters[1], use_batch_norm, dropout)
        self.dec0_2 = VGGBlock(filters[0] + filters[1] + filters[1], filters[0], use_batch_norm, dropout)
        
        self.dec2_1 = VGGBlock(filters[2] + filters[3], filters[2], use_batch_norm, dropout)
        self.dec1_2 = VGGBlock(filters[1] + filters[2] + filters[2], filters[1], use_batch_norm, dropout)
        self.dec0_3 = VGGBlock(filters[0] + filters[1] + filters[1] + filters[1], filters[0], use_batch_norm, dropout)
        
        self.dec3_1 = VGGBlock(filters[3] + filters[4], filters[3], use_batch_norm, dropout)
        self.dec2_2 = VGGBlock(filters[2] + filters[3] + filters[3], filters[2], use_batch_norm, dropout)
        self.dec1_3 = VGGBlock(filters[1] + filters[2] + filters[2] + filters[2], filters[1], use_batch_norm, dropout)
        self.dec0_4 = VGGBlock(filters[0] + filters[1] + filters[1] + filters[1] + filters[1], filters[0], use_batch_norm, dropout)
        
        # Final classification layers
        self.final = nn.Conv2d(filters[0], num_classes, 1)
        
        # Deep supervision layers
        if deep_supervision:
            self.final1 = nn.Conv2d(filters[0], num_classes, 1)
            self.final2 = nn.Conv2d(filters[0], num_classes, 1)
            self.final3 = nn.Conv2d(filters[0], num_classes, 1)
        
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
            Output tensor(s) for segmentation
        """
        # Encoder
        x0_0 = self.enc0(x)
        x1_0 = self.enc1(self.pool(x0_0))
        x2_0 = self.enc2(self.pool(x1_0))
        x3_0 = self.enc3(self.pool(x2_0))
        x4_0 = self.enc4(self.pool(x3_0))
        
        # Decoder with nested skip connections
        x0_1 = self.dec0_1(torch.cat([x0_0, self.up(x1_0)], 1))
        
        x1_1 = self.dec1_1(torch.cat([x1_0, self.up(x2_0)], 1))
        x0_2 = self.dec0_2(torch.cat([x0_0, x0_1, self.up(x1_1)], 1))
        
        x2_1 = self.dec2_1(torch.cat([x2_0, self.up(x3_0)], 1))
        x1_2 = self.dec1_2(torch.cat([x1_0, x1_1, self.up(x2_1)], 1))
        x0_3 = self.dec0_3(torch.cat([x0_0, x0_1, x0_2, self.up(x1_2)], 1))
        
        x3_1 = self.dec3_1(torch.cat([x3_0, self.up(x4_0)], 1))
        x2_2 = self.dec2_2(torch.cat([x2_0, x2_1, self.up(x3_1)], 1))
        x1_3 = self.dec1_3(torch.cat([x1_0, x1_1, x1_2, self.up(x2_2)], 1))
        x0_4 = self.dec0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, self.up(x1_3)], 1))
        
        # Final output
        output = self.final(x0_4)
        
        if self.deep_supervision and self.training:
            # Deep supervision outputs
            output1 = self.final1(x0_1)
            output2 = self.final2(x0_2)
            output3 = self.final3(x0_3)
            
            return [output, output1, output2, output3]
        
        return output
    
    def get_model_info(self) -> dict:
        """Get model information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            "model_name": "UNet++",
            "input_channels": self.input_channels,
            "num_classes": self.num_classes,
            "filters": self.filters,
            "deep_supervision": self.deep_supervision,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "architecture": "Nested Skip Connections with Deep Supervision"
        }

def test_unet_plus_plus():
    """Test UNet++ model"""
    print("Testing UNet++ model...")
    
    # Create model
    model = UNetPlusPlus(input_channels=3, num_classes=2, deep_supervision=True)
    
    # Test input
    x = torch.randn(1, 3, 512, 512)
    
    # Forward pass
    model.train()  # Enable deep supervision
    with torch.no_grad():
        outputs = model(x)
    
    print(f"Input shape: {x.shape}")
    if isinstance(outputs, list):
        print(f"Output shapes: {[out.shape for out in outputs]}")
    else:
        print(f"Output shape: {outputs.shape}")
    print(f"Model info: {model.get_model_info()}")
    print("UNet++ test completed successfully!")

if __name__ == "__main__":
    test_unet_plus_plus()

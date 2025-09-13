# models/cnn_regression.py
"""
CNN regression model implementation for coral reef ecosystem management system
Health score estimation using convolutional neural networks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Optional, Tuple

class CNNRegression(nn.Module):
    """
    CNN regression model for coral reef health estimation
    
    This model estimates coral reef health scores using
    a convolutional neural network with regression output.
    """
    
    def __init__(self, 
                 input_channels: int = 3,
                 num_classes: int = 1,
                 backbone: str = "resnet18",
                 dropout: float = 0.2,
                 use_pretrained: bool = True):
        """
        Initialize CNN regression model
        
        Args:
            input_channels: Number of input channels
            num_classes: Number of output values (usually 1 for regression)
            backbone: Backbone network architecture
            dropout: Dropout rate
            use_pretrained: Whether to use pretrained weights
        """
        super(CNNRegression, self).__init__()
        
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.backbone_name = backbone
        
        # Create backbone network
        self.backbone = self._create_backbone(backbone, use_pretrained)
        
        # Get backbone output features
        backbone_features = self._get_backbone_features(backbone)
        
        # Regression head
        self.regression_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(backbone_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _create_backbone(self, backbone: str, use_pretrained: bool) -> nn.Module:
        """Create backbone network"""
        
        if backbone == "resnet18":
            model = models.resnet18(pretrained=use_pretrained)
            # Modify first layer if input channels != 3
            if self.input_channels != 3:
                model.conv1 = nn.Conv2d(self.input_channels, 64, kernel_size=7, 
                                       stride=2, padding=3, bias=False)
            # Remove final classification layer
            model = nn.Sequential(*list(model.children())[:-1])
            
        elif backbone == "resnet34":
            model = models.resnet34(pretrained=use_pretrained)
            if self.input_channels != 3:
                model.conv1 = nn.Conv2d(self.input_channels, 64, kernel_size=7, 
                                       stride=2, padding=3, bias=False)
            model = nn.Sequential(*list(model.children())[:-1])
            
        elif backbone == "resnet50":
            model = models.resnet50(pretrained=use_pretrained)
            if self.input_channels != 3:
                model.conv1 = nn.Conv2d(self.input_channels, 64, kernel_size=7, 
                                       stride=2, padding=3, bias=False)
            model = nn.Sequential(*list(model.children())[:-1])
            
        elif backbone == "vgg16":
            model = models.vgg16(pretrained=use_pretrained)
            if self.input_channels != 3:
                model.features[0] = nn.Conv2d(self.input_channels, 64, kernel_size=3, 
                                             padding=1)
            model = nn.Sequential(
                model.features,
                nn.AdaptiveAvgPool2d((7, 7)),
                nn.Flatten(),
                *list(model.classifier.children())[:-1]  # Remove final layer
            )
            
        elif backbone == "efficientnet":
            try:
                import torchvision.models as models
                model = models.efficientnet_b0(pretrained=use_pretrained)
                if self.input_channels != 3:
                    model.features[0][0] = nn.Conv2d(self.input_channels, 32, 
                                                    kernel_size=3, stride=2, padding=1, bias=False)
                model = nn.Sequential(*list(model.children())[:-1])
            except ImportError:
                raise ImportError("EfficientNet requires torchvision >= 0.13.0")
            
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        return model
    
    def _get_backbone_features(self, backbone: str) -> int:
        """Get number of output features from backbone"""
        
        if backbone in ["resnet18", "resnet34"]:
            return 512
        elif backbone == "resnet50":
            return 2048
        elif backbone == "vgg16":
            return 4096
        elif backbone == "efficientnet":
            return 1280
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
    
    def _initialize_weights(self):
        """Initialize model weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, channels, height, width)
            
        Returns:
            Health score tensor of shape (batch_size, num_classes)
        """
        # Extract features using backbone
        features = self.backbone(x)
        
        # Regression prediction
        health_score = self.regression_head(features)
        
        return health_score
    
    def predict_health_score(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict health score with sigmoid activation
        
        Args:
            x: Input tensor
            
        Returns:
            Health score between 0 and 1
        """
        with torch.no_grad():
            output = self.forward(x)
            health_score = torch.sigmoid(output)
        return health_score
    
    def get_model_info(self) -> dict:
        """Get model information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            "model_name": "CNN Regression",
            "input_channels": self.input_channels,
            "num_classes": self.num_classes,
            "backbone": self.backbone_name,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "architecture": "CNN with Regression Head"
        }

def test_cnn_regression():
    """Test CNN regression model"""
    print("Testing CNN regression model...")
    
    # Create model
    model = CNNRegression(input_channels=3, num_classes=1, backbone="resnet18")
    
    # Test input
    x = torch.randn(1, 3, 224, 224)
    
    # Forward pass
    with torch.no_grad():
        output = model(x)
        health_score = model.predict_health_score(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Health score shape: {health_score.shape}")
    print(f"Model info: {model.get_model_info()}")
    print("CNN regression test completed successfully!")

if __name__ == "__main__":
    test_cnn_regression()

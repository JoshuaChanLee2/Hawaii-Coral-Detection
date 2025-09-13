# models/siamese_cnn.py
"""
Siamese CNN model implementation for coral reef ecosystem management system
Change detection using siamese network architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Optional, Tuple

class SiameseCNN(nn.Module):
    """
    Siamese CNN model for coral reef change detection
    
    This model uses a siamese network architecture to detect
    changes between two satellite images of the same location
    taken at different times.
    """
    
    def __init__(self, 
                 input_channels: int = 3, 
                 num_classes: int = 2,
                 backbone: str = "resnet18", 
                 dropout: float = 0.2,
                 embedding_dim: int = 256, 
                 use_pretrained: bool = True):
        """
        Initialize Siamese CNN model
        
        Args:
            input_channels: Number of input channels
            num_classes: Number of output classes
            backbone: Backbone network architecture
            dropout: Dropout rate
            embedding_dim: Dimension of feature embeddings
            use_pretrained: Whether to use pretrained weights
        """
        super(SiameseCNN, self).__init__()
        
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.backbone_name = backbone
        
        # Create backbone network
        self.backbone = self._create_backbone(backbone, use_pretrained)
        
        # Get backbone output features
        backbone_features = self._get_backbone_features(backbone)
        
        # Feature projection layers
        self.feature_projection = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(backbone_features, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        # Change detection head
        self.change_detector = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim // 2, num_classes)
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
            model = nn.Sequential(*list(model.children())[:-2])
            
        elif backbone == "resnet34":
            model = models.resnet34(pretrained=use_pretrained)
            if self.input_channels != 3:
                model.conv1 = nn.Conv2d(self.input_channels, 64, kernel_size=7, 
                                       stride=2, padding=3, bias=False)
            model = nn.Sequential(*list(model.children())[:-2])
            
        elif backbone == "resnet50":
            model = models.resnet50(pretrained=use_pretrained)
            if self.input_channels != 3:
                model.conv1 = nn.Conv2d(self.input_channels, 64, kernel_size=7, 
                                       stride=2, padding=3, bias=False)
            model = nn.Sequential(*list(model.children())[:-2])
            
        elif backbone == "vgg16":
            model = models.vgg16(pretrained=use_pretrained)
            if self.input_channels != 3:
                model.features[0] = nn.Conv2d(self.input_channels, 64, kernel_size=3, 
                                             padding=1)
            model = model.features
            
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
            return 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
    
    def _initialize_weights(self):
        """Initialize model weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for siamese network
        
        Args:
            x1: First image tensor (batch_size, channels, height, width)
            x2: Second image tensor (batch_size, channels, height, width)
            
        Returns:
            Change detection output (batch_size, num_classes)
        """
        # Extract features from both images
        features1 = self.backbone(x1)
        features2 = self.backbone(x2)
        
        # Project features to embedding space
        embedding1 = self.feature_projection(features1)
        embedding2 = self.feature_projection(features2)
        
        # Concatenate embeddings
        combined_embedding = torch.cat([embedding1, embedding2], dim=1)
        
        # Change detection
        change_output = self.change_detector(combined_embedding)
        
        return change_output
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from a single image
        
        Args:
            x: Input image tensor
            
        Returns:
            Feature embedding
        """
        features = self.backbone(x)
        embedding = self.feature_projection(features)
        return embedding
    
    def compute_similarity(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Compute similarity between two images
        
        Args:
            x1: First image tensor
            x2: Second image tensor
            
        Returns:
            Similarity score
        """
        embedding1 = self.extract_features(x1)
        embedding2 = self.extract_features(x2)
        
        # Compute cosine similarity
        similarity = F.cosine_similarity(embedding1, embedding2, dim=1)
        return similarity
    
    def get_model_info(self) -> dict:
        """Get model information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            "model_name": "Siamese CNN",
            "input_channels": self.input_channels,
            "num_classes": self.num_classes,
            "backbone": self.backbone_name,
            "embedding_dim": self.embedding_dim,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "architecture": "Siamese Network with Feature Comparison"
        }

def test_siamese_cnn():
    """Test Siamese CNN model"""
    print("Testing Siamese CNN model...")
    
    # Create model
    model = SiameseCNN(input_channels=3, num_classes=2, backbone="resnet18")
    
    # Test inputs
    x1 = torch.randn(1, 3, 224, 224)
    x2 = torch.randn(1, 3, 224, 224)
    
    # Forward pass
    with torch.no_grad():
        output = model(x1, x2)
        similarity = model.compute_similarity(x1, x2)
    
    print(f"Input shapes: {x1.shape}, {x2.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Similarity shape: {similarity.shape}")
    print(f"Model info: {model.get_model_info()}")
    print("Siamese CNN test completed successfully!")

if __name__ == "__main__":
    test_siamese_cnn()

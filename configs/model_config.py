# configs/model_config.py
"""
Model Configuration Classes
Coral reef ecosystem management system
"""

from dataclasses import dataclass
from typing import List, Dict, Any

@dataclass
class UNetConfig:
    """U-Net model configuration for coral reef segmentation"""
    name: str = "unet"
    input_channels: int = 3
    num_classes: int = 2
    filters: List[int] = None
    dropout: float = 0.2
    use_batch_norm: bool = True
    activation: str = "relu"
    
    def __post_init__(self):
        if self.filters is None:
            self.filters = [64, 128, 256, 512, 1024]

@dataclass
class UNetPlusPlusConfig:
    """UNet++ model configuration for coral reef change detection"""
    name: str = "unet_plus_plus"
    input_channels: int = 3
    num_classes: int = 2
    filters: List[int] = None
    dropout: float = 0.2
    use_batch_norm: bool = True
    activation: str = "relu"
    deep_supervision: bool = True
    
    def __post_init__(self):
        if self.filters is None:
            self.filters = [64, 128, 256, 512, 1024]

@dataclass
class SiameseCNNConfig:
    """Siamese CNN model configuration for coral reef change detection"""
    name: str = "siamese_cnn"
    input_channels: int = 3
    num_classes: int = 2
    backbone: str = "resnet18"
    dropout: float = 0.2
    embedding_dim: int = 256
    use_pretrained: bool = True

@dataclass
class CNNRegressionConfig:
    """CNN regression model configuration for coral health estimation"""
    name: str = "cnn_regression"
    input_channels: int = 3
    num_classes: int = 1
    backbone: str = "resnet18"
    dropout: float = 0.2
    use_pretrained: bool = True

# Default model configurations
DEFAULT_MODEL_CONFIGS = {
    "unet": UNetConfig(),
    "unet_plus_plus": UNetPlusPlusConfig(),
    "siamese_cnn": SiameseCNNConfig(),
    "cnn_regression": CNNRegressionConfig()
}

def get_model_config(model_name: str) -> Dict[str, Any]:
    """
    Get model configuration by name
    
    Args:
        model_name: Name of the model
        
    Returns:
        Model configuration dictionary
    """
    if model_name in DEFAULT_MODEL_CONFIGS:
        config = DEFAULT_MODEL_CONFIGS[model_name]
        return {
            'name': config.name,
            'input_channels': config.input_channels,
            'num_classes': config.num_classes,
            'filters': getattr(config, 'filters', None),
            'dropout': config.dropout,
            'use_batch_norm': getattr(config, 'use_batch_norm', True),
            'activation': getattr(config, 'activation', 'relu'),
            'backbone': getattr(config, 'backbone', None),
            'embedding_dim': getattr(config, 'embedding_dim', None),
            'use_pretrained': getattr(config, 'use_pretrained', True),
            'deep_supervision': getattr(config, 'deep_supervision', False)
        }
    else:
        raise ValueError(f"Unknown model: {model_name}")

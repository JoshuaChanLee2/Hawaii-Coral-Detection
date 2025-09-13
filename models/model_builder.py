# models/model_builder.py
"""
Model builder for coral reef ecosystem management system
Factory pattern for creating and configuring models
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Union
import logging

from .unet import UNet
from .unet_plus_plus import UNetPlusPlus
from .siamese_cnn import SiameseCNN
from .cnn_regression import CNNRegression

logger = logging.getLogger(__name__)

class ModelBuilder:
    """
    Model builder for coral reef ecosystem management system
    
    This class provides a factory pattern for creating and configuring
    different types of models used in coral reef monitoring.
    """
    
    def __init__(self):
        """Initialize model builder"""
        self.available_models = {
            "unet": UNet,
            "unet_plus_plus": UNetPlusPlus,
            "siamese_cnn": SiameseCNN,
            "cnn_regression": CNNRegression
        }
        
        logger.info("Model builder initialized")
    
    def create_model(self, model_type: str, config: Dict[str, Any]) -> nn.Module:
        """
        Create a model instance
        
        Args:
            model_type: Type of model to create
            config: Model configuration dictionary
            
        Returns:
            Model instance
        """
        if model_type not in self.available_models:
            raise ValueError(f"Unknown model type: {model_type}. "
                           f"Available models: {list(self.available_models.keys())}")
        
        model_class = self.available_models[model_type]
        
        try:
            # Create model with configuration
            model = model_class(**config)
            logger.info(f"Model created successfully: {model_type}")
            return model
            
        except Exception as e:
            logger.error(f"Failed to create model {model_type}: {e}")
            raise
    
    def get_model_info(self, model_type: str, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get model information without creating the model
        
        Args:
            model_type: Type of model
            config: Model configuration
            
        Returns:
            Model information dictionary
        """
        if model_type not in self.available_models:
            raise ValueError(f"Unknown model type: {model_type}")
        
        model_class = self.available_models[model_type]
        
        # Create temporary model to get info
        temp_model = model_class(**config)
        info = temp_model.get_model_info()
        
        # Clean up
        del temp_model
        
        return info
    
    def list_available_models(self) -> list:
        """
        List all available model types
        
        Returns:
            List of available model types
        """
        return list(self.available_models.keys())
    
    def get_default_config(self, model_type: str) -> Dict[str, Any]:
        """
        Get default configuration for a model type
        
        Args:
            model_type: Type of model
            
        Returns:
            Default configuration dictionary
        """
        default_configs = {
            "unet": {
                "input_channels": 3,
                "num_classes": 2,
                "filters": [64, 128, 256, 512, 1024],
                "dropout": 0.2,
                "use_batch_norm": True,
                "activation": "relu"
            },
            "unet_plus_plus": {
                "input_channels": 3,
                "num_classes": 2,
                "filters": [64, 128, 256, 512, 1024],
                "dropout": 0.2,
                "use_batch_norm": True,
                "activation": "relu",
                "deep_supervision": True
            },
            "siamese_cnn": {
                "input_channels": 3,
                "num_classes": 2,
                "backbone": "resnet18",
                "dropout": 0.2,
                "embedding_dim": 256,
                "use_pretrained": True
            },
            "cnn_regression": {
                "input_channels": 3,
                "num_classes": 1,
                "backbone": "resnet18",
                "dropout": 0.2,
                "use_pretrained": True
            }
        }
        
        if model_type not in default_configs:
            raise ValueError(f"Unknown model type: {model_type}")
        
        return default_configs[model_type]
    
    def validate_config(self, model_type: str, config: Dict[str, Any]) -> bool:
        """
        Validate model configuration
        
        Args:
            model_type: Type of model
            config: Model configuration
            
        Returns:
            True if configuration is valid
        """
        try:
            # Try to create model with given config
            model = self.create_model(model_type, config)
            
            # Test forward pass with dummy input
            dummy_input = torch.randn(1, config.get("input_channels", 3), 224, 224)
            
            if model_type == "siamese_cnn":
                # Siamese CNN needs two inputs
                with torch.no_grad():
                    _ = model(dummy_input, dummy_input)
            else:
                with torch.no_grad():
                    _ = model(dummy_input)
            
            logger.info(f"Configuration validation passed for {model_type}")
            return True
            
        except Exception as e:
            logger.error(f"Configuration validation failed for {model_type}: {e}")
            return False
    
    def create_model_from_checkpoint(self, 
                                   model_type: str, 
                                   config: Dict[str, Any],
                                   checkpoint_path: str,
                                   device: str = "cpu") -> nn.Module:
        """
        Create model and load from checkpoint
        
        Args:
            model_type: Type of model
            config: Model configuration
            checkpoint_path: Path to checkpoint file
            device: Device to load model on
            
        Returns:
            Model with loaded weights
        """
        # Create model
        model = self.create_model(model_type, config)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        
        model.to(device)
        model.eval()
        
        logger.info(f"Model loaded from checkpoint: {checkpoint_path}")
        return model

def create_model(model_type: str, 
                config: Optional[Dict[str, Any]] = None,
                checkpoint_path: Optional[str] = None,
                device: str = "cpu") -> nn.Module:
    """
    Convenience function to create a model
    
    Args:
        model_type: Type of model to create
        config: Model configuration (uses default if None)
        checkpoint_path: Path to checkpoint file (optional)
        device: Device to load model on
        
    Returns:
        Model instance
    """
    builder = ModelBuilder()
    
    # Use default co

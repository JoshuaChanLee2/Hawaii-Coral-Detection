# configs/__init__.py
"""
Configuration module for Coral Reef Ecosystem Management System
Satellite imagery-based coral bleaching detection and monitoring
"""

from .config import Config
from .model_config import (
    UNetConfig, 
    UNetPlusPlusConfig, 
    SiameseCNNConfig, 
    CNNRegressionConfig,
    DEFAULT_MODEL_CONFIGS,
    get_model_config
)

__all__ = [
    'Config',
    'UNetConfig',
    'UNetPlusPlusConfig', 
    'SiameseCNNConfig',
    'CNNRegressionConfig',
    'DEFAULT_MODEL_CONFIGS',
    'get_model_config'
]

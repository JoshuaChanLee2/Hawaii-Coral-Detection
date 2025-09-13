# configs/config.py
"""
Coral Reef Ecosystem Management System Configuration
Satellite imagery-based coral bleaching detection and monitoring system
"""

import torch
import os

class Config:
    """
    Configuration class for Coral Reef Ecosystem Management System
    
    This configuration file contains all the hyperparameters and settings
    used in the satellite imagery-based coral bleaching detection and
    monitoring system for coral reef ecosystem management.
    """
    
    # Device settings
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Data settings
    IMAGE_SIZE = 512
    BATCH_SIZE = 8
    NUM_WORKERS = 4
    
    # Model settings
    NUM_CLASSES = 2  # coral vs non-coral
    INPUT_CHANNELS = 3  # RGB or multi-channel
    
    # Training settings
    EPOCHS = 100
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    
    # Paths
    DATA_DIR = 'data/'
    MODEL_DIR = 'models/'
    LOG_DIR = 'experiments/logs/'
    
    # Model architectures
    UNET_FILTERS = [64, 128, 256, 512, 1024]
    UNET_DROPOUT = 0.2
    
    # Evaluation metrics
    METRICS = ['iou', 'f1_score', 'precision', 'recall']
    
    # Visualization
    COLORMAP = 'viridis'
    HEALTH_THRESHOLD = 0.5
    
    # Preprocessing modes
    PREPROCESSING_MODES = ['baseline', 'sobel', 'full']
    
    # Create directories if they don't exist
    @classmethod
    def create_directories(cls):
        """Create necessary directories for the project"""
        directories = [cls.DATA_DIR, cls.MODEL_DIR, cls.LOG_DIR]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    @classmethod
    def get_device_info(cls):
        """Get device information for logging"""
        if torch.cuda.is_available():
            return {
                'device': 'cuda',
                'device_name': torch.cuda.get_device_name(0),
                'device_count': torch.cuda.device_count(),
                'cuda_version': torch.version.cuda
            }
        else:
            return {
                'device': 'cpu',
                'device_name': 'CPU',
                'device_count': 1,
                'cuda_version': None
            }

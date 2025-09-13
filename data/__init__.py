# data/__init__.py
"""
Data processing module for Coral Reef Ecosystem Management System
Satellite imagery-based coral bleaching detection and monitoring
"""

from .coral_dataset import CoralDataset, CoralNetDataset, AllenCoralAtlasDataset
from .data_utils import CoralDataDownloader, download_coralnet_data, download_allen_coral_atlas_data
from .transforms import CoralTransforms, SatelliteImageTransforms

__all__ = [
    'CoralDataset',
    'CoralNetDataset', 
    'AllenCoralAtlasDataset',
    'CoralDataDownloader',
    'download_coralnet_data',
    'download_allen_coral_atlas_data',
    'CoralTransforms',
    'SatelliteImageTransforms'
]

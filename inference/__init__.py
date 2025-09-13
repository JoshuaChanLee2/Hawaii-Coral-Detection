# inference/__init__.py
"""
Real-time inference module for coral reef ecosystem management system
Satellite imagery-based coral bleaching detection and monitoring
"""

from .real_time_inference import RealTimeInferenceSystem
from .google_maps_api import GoogleMapsAPI
from .inference_pipeline import InferencePipeline

__all__ = [
    'RealTimeInferenceSystem',
    'GoogleMapsAPI', 
    'InferencePipeline'
]

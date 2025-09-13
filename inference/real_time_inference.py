# inference/real_time_inference.py
"""
Real-time inference system for coral reef ecosystem management
Satellite imagery-based coral bleaching detection and monitoring
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional, Any
import logging
from datetime import datetime
import json
import os
from pathlib import Path

from .google_maps_api import GoogleMapsAPI
from ..models.model_builder import ModelBuilder
from ..utils.preprocessing import SatelliteImagePreprocessor
from ..visualization.visualizer import CoralVisualizer

logger = logging.getLogger(__name__)

class RealTimeInferenceSystem:
    """
    Real-time coral reef monitoring inference system
    
    This class provides real-time inference capabilities for coral reef
    monitoring using satellite imagery and trained deep learning models.
    """
    
    def __init__(self, 
                 model_configs: Dict[str, Any],
                 google_maps_api_key: str,
                 device: str = "cuda",
                 cache_dir: str = "data/satellite_cache"):
        """
        Initialize the real-time inference system
        
        Args:
            model_configs: Model configuration dictionary
            google_maps_api_key: Google Maps API key
            device: Device to run inference on
            cache_dir: Directory for caching satellite images
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model_configs = model_configs
        
        # Initialize Google Maps API
        self.google_maps_api = GoogleMapsAPI(google_maps_api_key, cache_dir)
        
        # Initialize preprocessor
        self.preprocessor = SatelliteImagePreprocessor()
        
        # Initialize visualizer
        self.visualizer = CoralVisualizer()
        
        # Load models
        self.models = self._load_models()
        
        # Inference history
        self.inference_history = []
        
        logger.info(f"Real-time inference system initialized (Device: {self.device})")
    
    def _load_models(self) -> Dict[str, nn.Module]:
        """Load all required models"""
        
        models = {}
        model_builder = ModelBuilder()
        
        # U-Net for coral reef segmentation
        if "unet" in self.model_configs:
            unet_config = self.model_configs["unet"]
            models["unet"] = model_builder.create_model("unet", unet_config)
            models["unet"].to(self.device)
            models["unet"].eval()
            logger.info("U-Net model loaded successfully")
        
        # UNet++ for change detection
        if "unet_plus_plus" in self.model_configs:
            unetpp_config = self.model_configs["unet_plus_plus"]
            models["unet_plus_plus"] = model_builder.create_model("unet_plus_plus", unetpp_config)
            models["unet_plus_plus"].to(self.device)
            models["unet_plus_plus"].eval()
            logger.info("UNet++ model loaded successfully")
        
        # Siamese CNN for change detection
        if "siamese_cnn" in self.model_configs:
            siamese_config = self.model_configs["siamese_cnn"]
            models["siamese_cnn"] = model_builder.create_model("siamese_cnn", siamese_config)
            models["siamese_cnn"].to(self.device)
            models["siamese_cnn"].eval()
            logger.info("Siamese CNN model loaded successfully")
        
        # CNN regression for health estimation
        if "cnn_regression" in self.model_configs:
            regression_config = self.model_configs["cnn_regression"]
            models["cnn_regression"] = model_builder.create_model("cnn_regression", regression_config)
            models["cnn_regression"].to(self.device)
            models["cnn_regression"].eval()
            logger.info("CNN regression model loaded successfully")
        
        return models
    
    def predict_single_location(self, 
                              center: Tuple[float, float],
                              zoom: int = 18,
                              size: Tuple[int, int] = (640, 640)) -> Dict[str, Any]:
        """
        Perform inference on a single location
        
        Args:
            center: (latitude, longitude) center coordinates
            zoom: Zoom level
            size: Image size
            
        Returns:
            Inference results dictionary
        """
        
        logger.info(f"Starting inference for location: {center}")
        
        # Retrieve satellite image
        satellite_image = self.google_maps_api.get_satellite_image(
            center, zoom, size, maptype="satellite"
        )
        
        if satellite_image is None:
            logger.error(f"Failed to retrieve satellite image for: {center}")
            return {"error": "Satellite image retrieval failed"}
        
        # Preprocess image
        processed_image = self.preprocessor.preprocess_image(
            satellite_image, mode="full"
        )
        
        # Perform inference
        results = {}
        
        with torch.no_grad():
            # U-Net: Coral reef segmentation
            if "unet" in self.models:
                unet_input = torch.from_numpy(processed_image).float().unsqueeze(0).to(self.device)
                coral_mask = self.models["unet"](unet_input)
                coral_mask = torch.sigmoid(coral_mask).cpu().numpy()[0, 0]
                results["coral_mask"] = coral_mask
            
            # CNN regression: Health estimation
            if "cnn_regression" in self.models:
                regression_input = torch.from_numpy(processed_image).float().unsqueeze(0).to(self.device)
                health_score = self.models["cnn_regression"](regression_input)
                health_score = health_score.cpu().numpy()[0, 0]
                results["health_score"] = float(health_score)
            
            # Change detection (compare with previous image)
            if "siamese_cnn" in self.models and len(self.inference_history) > 0:
                prev_result = self.inference_history[-1]
                if "processed_image" in prev_result:
                    prev_image = prev_result["processed_image"]
                    change_score = self._detect_change(processed_image, prev_image)
                    results["change_score"] = change_score
        
        # Store results
        result = {
            "timestamp": datetime.now().isoformat(),
            "location": center,
            "zoom": zoom,
            "size": size,
            "satellite_image": satellite_image,
            "processed_image": processed_image,
            "results": results,
            "api_usage": self.google_maps_api.get_api_usage_info()
        }
        
        self.inference_history.append(result)
        
        # Create visualizations
        visualization = self._create_visualization(result)
        result["visualization"] = visualization
        
        logger.info(f"Inference completed for location: {center}")
        return result
    
    def predict_coral_reef_areas(self, 
                               zoom: int = 18,
                               size: Tuple[int, int] = (640, 640)) -> Dict[str, Dict[str, Any]]:
        """
        Perform inference on major coral reef areas
        
        Args:
            zoom: Zoom level
            size: Image size
            
        Returns:
            Dictionary mapping area names to inference results
        """
        
        logger.info("Starting coral reef areas inference...")
        
        # Retrieve coral reef area images
        coral_reef_images = self.google_maps_api.get_coral_reef_areas(zoom, size)
        
        results = {}
        
        for area_name, satellite_image in coral_reef_images.items():
            if satellite_image is not None:
                # Preprocess image
                processed_image = self.preprocessor.preprocess_image(
                    satellite_image, mode="full"
                )
                
                # Perform inference
                area_results = {}
                
                with torch.no_grad():
                    # U-Net: Coral reef segmentation
                    if "unet" in self.models:
                        unet_input = torch.from_numpy(processed_image).float().unsqueeze(0).to(self.device)
                        coral_mask = self.models["unet"](unet_input)
                        coral_mask = torch.sigmoid(coral_mask).cpu().numpy()[0, 0]
                        area_results["coral_mask"] = coral_mask
                    
                    # CNN regression: Health estimation
                    if "cnn_regression" in self.models:
                        regression_input = torch.from_numpy(processed_image).float().unsqueeze(0).to(self.device)
                        health_score = self.models["cnn_regression"](regression_input)
                        health_score = health_score.cpu().numpy()[0, 0]
                        area_results["health_score"] = float(health_score)
                
                # Store results
                results[area_name] = {
                    "timestamp": datetime.now().isoformat(),
                    "satellite_image": satellite_image,
                    "processed_image": processed_image,
                    "results": area_results
                }
                
                logger.info(f"Inference completed for {area_name}")
        
        return results
    
    def _detect_change(self, 
                      current_image: np.ndarray, 
                      previous_image: np.ndarray) -> float:
        """Detect changes between current and previous images"""
        
        if "siamese_cnn" in self.models:
            # Use Siamese CNN for change detection
            current_tensor = torch.from_numpy(current_image).float().unsqueeze(0).to(self.device)
            previous_tensor = torch.from_numpy(previous_image).float().unsqueeze(0).to(self.device)
            
            change_score = self.models["siamese_cnn"](current_tensor, previous_tensor)
            return float(change_score.cpu().numpy()[0, 0])
        
        else:
            # Simple pixel difference-based change detection
            diff = np.abs(current_image - previous_image)
            change_score = np.mean(diff)
            return float(change_score)
    
    def _create_visualization(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Create visualizations for inference results"""
        
        visualization = {}
        
        # Health score heatmap
        if "health_score" in result["results"]:
            health_heatmap = self.visualizer.create_health_heatmap(
                result["satellite_image"],
                result["results"]["health_score"]
            )
            visualization["health_heatmap"] = health_heatmap
        
        # Coral reef mask
        if "coral_mask" in result["results"]:
            coral_visualization = self.visualizer.visualize_coral_mask(
                result["satellite_image"],
                result["results"]["coral_mask"]
            )
            visualization["coral_mask"] = coral_visualization
        
        # Change detection
        if "change_score" in result["results"]:
            change_visualization = self.visualizer.visualize_change_detection(
                result["satellite_image"],
                result["results"]["change_score"]
            )
            visualization["change_detection"] = change_visualization
        
        return visualization
    
    def get_inference_history(self) -> List[Dict[str, Any]]:
        """Get inference history"""
        return self.inference_history
    
    def save_results(self, 
                    results: Dict[str, Any], 
                    output_dir: str = "results/inference"):
        """Save inference results"""
        
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save JSON results
        json_path = os.path.join(output_dir, f"inference_results_{timestamp}.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            serializable_results = self._make_serializable(results)
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        
        # Save visualizations
        if "visualization" in results:
            vis_dir = os.path.join(output_dir, "visualizations")
            os.makedirs(vis_dir, exist_ok=True)
            
            for vis_type, vis_data in results["visualization"].items():
                vis_path = os.path.join(vis_dir, f"{vis_type}_{timestamp}.png")
                cv2.imwrite(vis_path, vis_data)
        
        logger.info(f"Inference results saved to: {output_dir}")
    
    def _make_serializable(self, obj: Any) -> Any:
        """Convert numpy arrays to JSON serializable format"""
        
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: self._make_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        else:
            return obj

# inference/google_maps_api.py
"""
Google Maps API integration for coral reef ecosystem management system
Satellite imagery collection and management
"""

import requests
import numpy as np
import cv2
from PIL import Image
import io
import os
from typing import Tuple, Optional, List, Dict, Any
import logging
from datetime import datetime
import json
import time

logger = logging.getLogger(__name__)

class GoogleMapsAPI:
    """
    Google Maps API integration for satellite imagery collection
    
    This class provides functionality to collect satellite imagery
    from Google Maps API for coral reef monitoring and analysis.
    """
    
    def __init__(self, api_key: str, cache_dir: str = "data/satellite_cache"):
        """
        Initialize the Google Maps API client
        
        Args:
            api_key: Google Maps API key
            cache_dir: Directory for caching satellite images
        """
        self.api_key = api_key
        self.cache_dir = cache_dir
        self.base_url = "https://maps.googleapis.com/maps/api/staticmap"
        
        # Create cache directory
        os.makedirs(cache_dir, exist_ok=True)
        
        # API usage tracking
        self.request_count = 0
        self.daily_limit = 1000  # Google Maps API daily limit
        self.last_reset_date = datetime.now().date()
        
        logger.info(f"Google Maps API client initialized with cache directory: {cache_dir}")
    
    def get_satellite_image(self, 
                          center: Tuple[float, float],
                          zoom: int = 18,
                          size: Tuple[int, int] = (640, 640),
                          maptype: str = "satellite",
                          format: str = "png",
                          cache: bool = True) -> Optional[np.ndarray]:
        """
        Retrieve satellite image from Google Maps API
        
        Args:
            center: (latitude, longitude) center coordinates
            zoom: Zoom level (1-20, higher means more detail)
            size: Image size (width, height)
            maptype: Map type (satellite, hybrid, terrain)
            format: Image format (png, jpg)
            cache: Whether to use caching
            
        Returns:
            Satellite image as numpy array (BGR format)
        """
        
        # Check daily limit
        if self._is_daily_limit_reached():
            logger.warning("Daily API request limit reached")
            return None
        
        # Check cache first
        if cache:
            cached_image = self._load_from_cache(center, zoom, size, maptype)
            if cached_image is not None:
                logger.info(f"Loaded image from cache: {center}")
                return cached_image
        
        try:
            # Prepare API request parameters
            params = {
                'center': f"{center[0]},{center[1]}",
                'zoom': zoom,
                'size': f"{size[0]}x{size[1]}",
                'maptype': maptype,
                'format': format,
                'key': self.api_key
            }
            
            # Make API request
            response = requests.get(self.base_url, params=params, timeout=30)
            response.raise_for_status()
            
            # Convert response to image
            image = Image.open(io.BytesIO(response.content))
            image_array = np.array(image)
            
            # Convert RGB to BGR for OpenCV compatibility
            if len(image_array.shape) == 3:
                image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
            
            # Save to cache
            if cache:
                self._save_to_cache(image_array, center, zoom, size, maptype)
            
            self.request_count += 1
            logger.info(f"Satellite image retrieved: {center}, requests: {self.request_count}")
            
            return image_array
            
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {e}")
            return None
        except Exception as e:
            logger.error(f"Image processing error: {e}")
            return None
    
    def get_multiple_images(self, 
                          coordinates: List[Tuple[float, float]],
                          zoom: int = 18,
                          size: Tuple[int, int] = (640, 640),
                          maptype: str = "satellite") -> List[Optional[np.ndarray]]:
        """
        Retrieve multiple satellite images
        
        Args:
            coordinates: List of (latitude, longitude) coordinates
            zoom: Zoom level
            size: Image size
            maptype: Map type
            
        Returns:
            List of satellite images
        """
        images = []
        
        for coord in coordinates:
            image = self.get_satellite_image(coord, zoom, size, maptype)
            images.append(image)
            
            # Rate limiting
            time.sleep(0.1)
        
        return images
    
    def get_coral_reef_areas(self, 
                           zoom: int = 18,
                           size: Tuple[int, int] = (640, 640)) -> Dict[str, np.ndarray]:
        """
        Retrieve satellite images for major coral reef areas
        
        Args:
            zoom: Zoom level
            size: Image size
            
        Returns:
            Dictionary mapping area names to images
        """
        
        # Major coral reef area coordinates
        coral_reef_areas = {
            "Hanauma_Bay": (21.2707, -157.6936),
            "Waikiki": (21.2769, -157.8297),
            "Kaneohe_Bay": (21.4500, -157.8000),
            "Molokini_Crater": (20.6303, -156.4950),
            "Kealakekua_Bay": (19.4750, -155.9167),
            "Honaunau_Bay": (19.4167, -155.9000),
            "Kahaluu_Bay": (19.5833, -155.9667),
            "Two_Step": (19.4167, -155.9000),
            "Great_Barrier_Reef": (-18.2871, 147.6992),
            "Red_Sea": (22.0000, 38.5000),
            "Caribbean": (18.2208, -66.5901),
            "Maldives": (3.2028, 73.2207)
        }
        
        images = {}
        
        for area_name, coord in coral_reef_areas.items():
            logger.info(f"Retrieving satellite image for {area_name}...")
            image = self.get_satellite_image(coord, zoom, size)
            
            if image is not None:
                images[area_name] = image
            else:
                logger.warning(f"Failed to retrieve image for {area_name}")
        
        return images
    
    def _is_daily_limit_reached(self) -> bool:
        """Check if daily API limit is reached"""
        
        # Reset counter if new day
        current_date = datetime.now().date()
        if current_date != self.last_reset_date:
            self.request_count = 0
            self.last_reset_date = current_date
        
        return self.request_count >= self.daily_limit
    
    def _load_from_cache(self, 
                        center: Tuple[float, float],
                        zoom: int,
                        size: Tuple[int, int],
                        maptype: str) -> Optional[np.ndarray]:
        """Load image from cache"""
        
        cache_filename = self._get_cache_filename(center, zoom, size, maptype)
        cache_path = os.path.join(self.cache_dir, cache_filename)
        
        if os.path.exists(cache_path):
            try:
                image = cv2.imread(cache_path)
                return image
            except Exception as e:
                logger.warning(f"Cache load failed: {e}")
        
        return None
    
    def _save_to_cache(self, 
                      image: np.ndarray,
                      center: Tuple[float, float],
                      zoom: int,
                      size: Tuple[int, int],
                      maptype: str):
        """Save image to cache"""
        
        cache_filename = self._get_cache_filename(center, zoom, size, maptype)
        cache_path = os.path.join(self.cache_dir, cache_filename)
        
        try:
            cv2.imwrite(cache_path, image)
        except Exception as e:
            logger.warning(f"Cache save failed: {e}")
    
    def _get_cache_filename(self, 
                           center: Tuple[float, float],
                           zoom: int,
                           size: Tuple[int, int],
                           maptype: str) -> str:
        """Generate cache filename"""
        
        lat, lon = center
        filename = f"satellite_{lat:.4f}_{lon:.4f}_z{zoom}_{size[0]}x{size[1]}_{maptype}.png"
        return filename
    
    def get_api_usage_info(self) -> Dict[str, Any]:
        """Get API usage information"""
        
        return {
            "request_count": self.request_count,
            "daily_limit": self.daily_limit,
            "remaining_requests": self.daily_limit - self.request_count,
            "usage_percentage": (self.request_count / self.daily_limit) * 100,
            "last_reset_date": str(self.last_reset_date)
        }
    
    def reset_daily_counter(self):
        """Reset daily request counter"""
        self.request_count = 0
        self.last_reset_date = datetime.now().date()
        logger.info("Daily API request counter reset")
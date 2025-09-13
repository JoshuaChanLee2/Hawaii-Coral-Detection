# data/transforms.py
"""
Data transformation utilities for coral reef ecosystem management system
Satellite imagery preprocessing and augmentation
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
import numpy as np
import cv2
from PIL import Image
from typing import Tuple, Optional, List, Dict, Any
import random

class CoralTransforms:
    """
    Coral reef image transformation utilities
    
    This class provides various transformation methods for coral reef images
    including preprocessing, augmentation, and normalization.
    """
    
    def __init__(self, image_size: Tuple[int, int] = (512, 512)):
        """
        Initialize the transformation utilities
        
        Args:
            image_size: Target image size (height, width)
        """
        self.image_size = image_size
    
    def get_training_transforms(self) -> transforms.Compose:
        """
        Get training data transformations
        
        Returns:
            Composed transforms for training
        """
        return transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=90),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def get_validation_transforms(self) -> transforms.Compose:
        """
        Get validation data transformations
        
        Returns:
            Composed transforms for validation
        """
        return transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def get_test_transforms(self) -> transforms.Compose:
        """
        Get test data transformations
        
        Returns:
            Composed transforms for testing
        """
        return transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

class SatelliteImageTransforms:
    """
    Satellite image specific transformation utilities
    
    This class provides specialized transformations for satellite imagery
    including vegetation index calculation and edge detection.
    """
    
    def __init__(self, image_size: Tuple[int, int] = (512, 512)):
        """
        Initialize the satellite image transforms
        
        Args:
            image_size: Target image size (height, width)
        """
        self.image_size = image_size
    
    def calculate_ndvi(self, red: np.ndarray, nir: np.ndarray) -> np.ndarray:
        """
        Calculate Normalized Difference Vegetation Index (NDVI)
        
        Args:
            red: Red band image
            nir: Near-infrared band image
            
        Returns:
            NDVI image
        """
        # Avoid division by zero
        denominator = nir + red
        denominator[denominator == 0] = 1e-10
        
        ndvi = (nir - red) / denominator
        return np.clip(ndvi, -1, 1)
    
    def calculate_gndvi(self, green: np.ndarray, nir: np.ndarray) -> np.ndarray:
        """
        Calculate Green Normalized Difference Vegetation Index (GNDVI)
        
        Args:
            green: Green band image
            nir: Near-infrared band image
            
        Returns:
            GNDVI image
        """
        denominator = nir + green
        denominator[denominator == 0] = 1e-10
        
        gndvi = (nir - green) / denominator
        return np.clip(gndvi, -1, 1)
    
    def calculate_bndvi(self, blue: np.ndarray, nir: np.ndarray) -> np.ndarray:
        """
        Calculate Blue Normalized Difference Vegetation Index (BNDVI)
        
        Args:
            blue: Blue band image
            nir: Near-infrared band image
            
        Returns:
            BNDVI image
        """
        denominator = nir + blue
        denominator[denominator == 0] = 1e-10
        
        bndvi = (nir - blue) / denominator
        return np.clip(bndvi, -1, 1)
    
    def sobel_edge_detection(self, image: np.ndarray) -> np.ndarray:
        """
        Apply Sobel edge detection
        
        Args:
            image: Input image
            
        Returns:
            Edge detected image
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Sobel edge detection
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        # Calculate magnitude
        magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        
        # Normalize to 0-255
        magnitude = np.uint8(255 * magnitude / np.max(magnitude))
        
        return magnitude
    
    def preprocess_satellite_image(self, 
                                 image: np.ndarray, 
                                 mode: str = "full") -> np.ndarray:
        """
        Preprocess satellite image based on mode
        
        Args:
            image: Input satellite image
            mode: Preprocessing mode ('baseline', 'sobel', 'full')
            
        Returns:
            Preprocessed image
        """
        if mode == "baseline":
            # Basic preprocessing
            processed = cv2.resize(image, self.image_size)
            processed = processed.astype(np.float32) / 255.0
            return processed
        
        elif mode == "sobel":
            # Sobel edge detection
            processed = self.sobel_edge_detection(image)
            processed = cv2.resize(processed, self.image_size)
            processed = processed.astype(np.float32) / 255.0
            return processed
        
        elif mode == "full":
            # Full preprocessing with vegetation indices
            processed = cv2.resize(image, self.image_size)
            processed = processed.astype(np.float32) / 255.0
            
            # Calculate vegetation indices if multi-channel
            if processed.shape[2] >= 4:  # RGB + NIR
                red = processed[:, :, 0]
                green = processed[:, :, 1]
                blue = processed[:, :, 2]
                nir = processed[:, :, 3]
                
                # Calculate indices
                ndvi = self.calculate_ndvi(red, nir)
                gndvi = self.calculate_gndvi(green, nir)
                bndvi = self.calculate_bndvi(blue, nir)
                
                # Stack indices
                indices = np.stack([ndvi, gndvi, bndvi], axis=2)
                processed = np.concatenate([processed, indices], axis=2)
            
            return processed
        
        else:
            raise ValueError(f"Unknown preprocessing mode: {mode}")
    
    def augment_satellite_image(self, 
                              image: np.ndarray, 
                              mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Apply data augmentation to satellite image
        
        Args:
            image: Input image
            mask: Optional mask for segmentation
            
        Returns:
            Augmented image and mask
        """
        # Random horizontal flip
        if random.random() > 0.5:
            image = cv2.flip(image, 1)
            if mask is not None:
                mask = cv2.flip(mask, 1)
        
        # Random vertical flip
        if random.random() > 0.5:
            image = cv2.flip(image, 0)
            if mask is not None:
                mask = cv2.flip(mask, 0)
        
        # Random rotation
        if random.random() > 0.5:
            angle = random.uniform(-90, 90)
            h, w = image.shape[:2]
            center = (w // 2, h // 2)
            
            # Rotate image
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            image = cv2.warpAffine(image, rotation_matrix, (w, h))
            
            # Rotate mask if provided
            if mask is not None:
                mask = cv2.warpAffine(mask, rotation_matrix, (w, h))
        
        # Random brightness adjustment
        if random.random() > 0.5:
            brightness = random.uniform(0.8, 1.2)
            image = np.clip(image * brightness, 0, 1)
        
        return image, mask

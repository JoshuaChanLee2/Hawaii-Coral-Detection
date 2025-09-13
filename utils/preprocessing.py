# utils/preprocessing.py
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from typing import Tuple, Optional

class SatelliteImagePreprocessor:
    """
    Satellite image preprocessing class.
    Implements the preprocessing methods proposed in the paper.
    """
    
    def __init__(self, image_size: int = 512):
        self.image_size = image_size
        
    def calculate_ndvi(self, red: np.ndarray, nir: np.ndarray) -> np.ndarray:
        """
        Calculate NDVI (Normalized Difference Vegetation Index).
        NDVI = (NIR - Red) / (NIR + Red)
        """
        # Prevent division by zero
        denominator = nir + red
        denominator[denominator == 0] = 1e-8
        
        ndvi = (nir - red) / denominator
        # Normalize from -1 ~ 1 range to 0 ~ 1
        ndvi = (ndvi + 1) / 2
        return ndvi
    
    def calculate_gndvi(self, green: np.ndarray, nir: np.ndarray) -> np.ndarray:
        """
        Calculate GNDVI (Green Normalized Difference Vegetation Index).
        GNDVI = (NIR - Green) / (NIR + Green)
        """
        denominator = nir + green
        denominator[denominator == 0] = 1e-8
        
        gndvi = (nir - green) / denominator
        gndvi = (gndvi + 1) / 2
        return gndvi
    
    def calculate_bndvi(self, blue: np.ndarray, nir: np.ndarray) -> np.ndarray:
        """
        Calculate BNDVI (Blue Normalized Difference Vegetation Index).
        BNDVI = (NIR - Blue) / (NIR + Blue)
        """
        denominator = nir + blue
        denominator[denominator == 0] = 1e-8
        
        bndvi = (nir - blue) / denominator
        bndvi = (bndvi + 1) / 2
        return bndvi
    
    def sobel_edge_detection(self, image: np.ndarray) -> np.ndarray:
        """
        Sobel edge detection.
        """
        if len(image.shape) == 3:
            # Convert to grayscale if RGB image
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
            
        # Sobel edge detection
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        # Calculate edge magnitude
        edge_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        
        # Normalize to 0-1 range
        edge_magnitude = edge_magnitude / edge_magnitude.max()
        
        return edge_magnitude
    
    def preprocess_satellite_image(self, 
                                 image: np.ndarray, 
                                 mode: str = 'baseline') -> np.ndarray:
        """
        Preprocess satellite image.
        
        Args:
            image: Input image (H, W, C) or (H, W).
            mode: One of 'baseline', 'sobel', 'full'.
            
        Returns:
            Preprocessed image.
        """
        # Resize image
        if len(image.shape) == 3:
            image = cv2.resize(image, (self.image_size, self.image_size))
        else:
            image = cv2.resize(image, (self.image_size, self.image_size))
            
        if mode == 'baseline':
            # Single channel (grayscale)
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image
            return gray.astype(np.float32) / 255.0
            
        elif mode == 'sobel':
            # 2 channels: grayscale + Sobel edge
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image
                
            sobel = self.sobel_edge_detection(gray)
            gray_norm = gray.astype(np.float32) / 255.0
            
            return np.stack([gray_norm, sobel], axis=0)
            
        elif mode == 'full':
            # 3 channels: grayscale + Sobel + NDVI
            if len(image.shape) == 3 and image.shape[2] >= 4:
                # If RGB + NIR channels are available
                red = image[:, :, 0].astype(np.float32)
                green = image[:, :, 1].astype(np.float32)
                blue = image[:, :, 2].astype(np.float32)
                nir = image[:, :, 3].astype(np.float32)
                
                # Calculate NDVI
                ndvi = self.calculate_ndvi(red, nir)
                
                # Grayscale
                gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY)
                gray_norm = gray.astype(np.float32) / 255.0
                
                # Sobel edge
                sobel = self.sobel_edge_detection(gray)
                
                return np.stack([gray_norm, sobel, ndvi], axis=0)
            else:
                # Use GNDVI if only RGB is available
                red = image[:, :, 0].astype(np.float32)
                green = image[:, :, 1].astype(np.float32)
                blue = image[:, :, 2].astype(np.float32)
                
                # Calculate GNDVI (difference between green and red)
                gndvi = self.calculate_gndvi(green, red)
                
                # Grayscale
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                gray_norm = gray.astype(np.float32) / 255.0
                
                # Sobel edge
                sobel = self.sobel_edge_detection(gray)
                
                return np.stack([gray_norm, sobel, gndvi], axis=0)
        
        else:
            raise ValueError(f"Unknown mode: {mode}")

class DataAugmentation:
    """
    Data augmentation class.
    Implements augmentation techniques used in the paper.
    """
    
    def __init__(self, image_size: int = 512):
        self.image_size = image_size
        
    def get_transforms(self, is_training: bool = True):
        """
        Define transforms for training/validation.
        """
        if is_training:
            return transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((self.image_size, self.image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=90),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])  # Normalize to -1 ~ 1 range
            ])
        else:
            return transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])

def test_preprocessing():
    """
    Test preprocessing functions.
    """
    # Create a dummy image for testing
    dummy_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    preprocessor = SatelliteImagePreprocessor()
    
    # Test preprocessing for each mode
    baseline = preprocessor.preprocess_satellite_image(dummy_image, 'baseline')
    sobel = preprocessor.preprocess_satellite_image(dummy_image, 'sobel')
    full = preprocessor.preprocess_satellite_image(dummy_image, 'full')
    
    print(f"Baseline shape: {baseline.shape}")
    print(f"Sobel shape: {sobel.shape}")
    print(f"Full shape: {full.shape}")
    
    return baseline, sobel, full

if __name__ == "__main__":
    test_preprocessing()


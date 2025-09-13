# data/coral_dataset.py
"""
Coral reef dataset classes for ecosystem management system
Satellite imagery-based coral bleaching detection and monitoring
"""

import os
import json
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from .transforms import CoralTransforms, SatelliteImageTransforms
from .data_utils import CoralDataDownloader

logger = logging.getLogger(__name__)

class CoralDataset(Dataset):
    """
    Unified coral reef dataset class
    
    This class provides a unified interface for coral reef datasets
    combining CoralNet and Allen Coral Atlas datasets.
    """
    
    def __init__(self, 
                 data_dir: str,
                 split: str = 'train',
                 task_type: str = 'segmentation',
                 image_size: Tuple[int, int] = (512, 512),
                 preprocessing_mode: str = 'full',
                 augment: bool = False):
        """
        Initialize the coral dataset
        
        Args:
            data_dir: Directory containing the dataset
            split: Dataset split ('train', 'val', 'test')
            task_type: Task type ('segmentation', 'classification', 'regression')
            image_size: Target image size
            preprocessing_mode: Preprocessing mode ('baseline', 'sobel', 'full')
            augment: Whether to apply data augmentation
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.task_type = task_type
        self.image_size = image_size
        self.preprocessing_mode = preprocessing_mode
        self.augment = augment
        
        # Initialize transforms
        self.coral_transforms = CoralTransforms(image_size)
        self.satellite_transforms = SatelliteImageTransforms(image_size)
        
        # Load dataset metadata
        self.metadata = self._load_metadata()
        self.samples = self._load_samples()
        
        logger.info(f"Loaded {len(self.samples)} samples for {split} split")
    
    def _load_metadata(self) -> Dict[str, Any]:
        """Load dataset metadata"""
        metadata_file = self.data_dir / "metadata.json"
        
        if not metadata_file.exists():
            logger.warning(f"No metadata file found at: {metadata_file}")
            return {}
        
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        return metadata
    
    def _load_samples(self) -> List[Dict[str, Any]]:
        """Load dataset samples"""
        samples = []
        split_dir = self.data_dir / self.split
        
        if not split_dir.exists():
            logger.error(f"Split directory not found: {split_dir}")
            return samples
        
        # Load image files
        images_dir = split_dir / "images"
        masks_dir = split_dir / "masks"
        
        if not images_dir.exists():
            logger.error(f"Images directory not found: {images_dir}")
            return samples
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.tif', '.tiff']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(images_dir.glob(f"*{ext}"))
            image_files.extend(images_dir.glob(f"*{ext.upper()}"))
        
        # Create samples
        for image_file in image_files:
            sample = {
                'image_path': str(image_file),
                'image_id': image_file.stem
            }
            
            # Find corresponding mask
            mask_file = masks_dir / f"{image_file.stem}.png"
            if mask_file.exists():
                sample['mask_path'] = str(mask_file)
            else:
                sample['mask_path'] = None
            
            samples.append(sample)
        
        return samples
    
    def __len__(self) -> int:
        """Return the number of samples"""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a sample from the dataset
        
        Args:
            idx: Sample index
            
        Returns:
            Sample dictionary
        """
        sample = self.samples[idx]
        
        # Load image
        image = self._load_image(sample['image_path'])
        
        # Load mask if available
        mask = None
        if sample['mask_path'] is not None:
            mask = self._load_mask(sample['mask_path'])
        
        # Apply preprocessing
        if self.preprocessing_mode in ['sobel', 'full']:
            image = self.satellite_transforms.preprocess_satellite_image(
                image, self.preprocessing_mode
            )
        else:
            image = self.satellite_transforms.preprocess_satellite_image(
                image, 'baseline'
            )
        
        # Apply augmentation for training
        if self.augment and self.split == 'train':
            image, mask = self.satellite_transforms.augment_satellite_image(image, mask)
        
        # Convert to tensor
        image = torch.from_numpy(image).float()
        if len(image.shape) == 2:
            image = image.unsqueeze(0)
        elif len(image.shape) == 3:
            image = image.permute(2, 0, 1)
        
        result = {
            'image': image,
            'image_id': sample['image_id']
        }
        
        # Add task-specific targets
        if self.task_type == 'segmentation' and mask is not None:
            mask = torch.from_numpy(mask).long()
            result['mask'] = mask
        
        elif self.task_type == 'classification':
            # Extract class from metadata or filename
            class_id = self._extract_class_id(sample['image_id'])
            result['class_id'] = torch.tensor(class_id, dtype=torch.long)
        
        elif self.task_type == 'regression':
            # Extract health score from metadata or filename
            health_score = self._extract_health_score(sample['image_id'])
            result['health_score'] = torch.tensor(health_score, dtype=torch.float)
        
        return result
    
    def _load_image(self, image_path: str) -> np.ndarray:
        """Load image from file"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return image
        
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            # Return a dummy image
            return np.zeros((self.image_size[0], self.image_size[1], 3), dtype=np.uint8)
    
    def _load_mask(self, mask_path: str) -> np.ndarray:
        """Load mask from file"""
        try:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"Could not load mask: {mask_path}")
            
            return mask
        
        except Exception as e:
            logger.error(f"Error loading mask {mask_path}: {e}")
            # Return a dummy mask
            return np.zeros((self.image_size[0], self.image_size[1]), dtype=np.uint8)
    
    def _extract_class_id(self, image_id: str) -> int:
        """Extract class ID from image ID or metadata"""
        # This is a placeholder implementation
        # In practice, you would extract this from metadata or filename
        return 0  # Default to coral class
    
    def _extract_health_score(self, image_id: str) -> float:
        """Extract health score from image ID or metadata"""
        # This is a placeholder implementation
        # In practice, you would extract this from metadata or filename
        return 0.5  # Default health score

class CoralNetDataset(CoralDataset):
    """
    NOAA CoralNet dataset class
    
    Specialized dataset class for NOAA CoralNet data.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dataset_type = "coralnet"

class AllenCoralAtlasDataset(CoralDataset):
    """
    Allen Coral Atlas dataset class
    
    Specialized dataset class for Allen Coral Atlas data.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dataset_type = "allen_coral_atlas"

def create_dataloader(dataset: Dataset, 
                     batch_size: int = 8, 
                     shuffle: bool = True, 
                     num_workers: int = 4) -> DataLoader:
    """
    Create a DataLoader for the dataset
    
    Args:
        dataset: Dataset to create loader for
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        
    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

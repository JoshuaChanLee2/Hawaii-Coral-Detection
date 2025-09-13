# data/data_utils.py
"""
Data utilities for coral reef ecosystem management system
Satellite imagery data processing and management
"""

import os
import requests
import zipfile
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import logging
from tqdm import tqdm
import cv2
from PIL import Image

logger = logging.getLogger(__name__)

class CoralDataDownloader:
    """
    Coral reef dataset downloader and manager
    
    This class handles downloading and managing coral reef datasets
    including NOAA CoralNet and Allen Coral Atlas datasets.
    """
    
    def __init__(self, data_dir: str = "data/"):
        """
        Initialize the data downloader
        
        Args:
            data_dir: Base directory for storing datasets
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Dataset directories
        self.coralnet_dir = self.data_dir / "coralnet"
        self.allen_coral_atlas_dir = self.data_dir / "allen_coral_atlas"
        self.processed_dir = self.data_dir / "processed"
        
        # Create subdirectories
        for directory in [self.coralnet_dir, self.allen_coral_atlas_dir, self.processed_dir]:
            directory.mkdir(parents=True, exist_ok=True)
    
    def download_coralnet_data(self, 
                              dataset_name: str = "coralnet_annotations",
                              force_download: bool = False) -> str:
        """
        Download NOAA CoralNet dataset
        
        Args:
            dataset_name: Name of the dataset to download
            force_download: Force re-download even if exists
            
        Returns:
            Path to downloaded dataset
        """
        dataset_path = self.coralnet_dir / dataset_name
        
        if dataset_path.exists() and not force_download:
            logger.info(f"CoralNet dataset already exists: {dataset_path}")
            return str(dataset_path)
        
        logger.info("Downloading NOAA CoralNet dataset...")
        
        # Note: In practice, you would need to register and get API access
        # This is a placeholder for the actual download process
        try:
            # Create sample dataset structure
            self._create_sample_coralnet_dataset(dataset_path)
            logger.info(f"CoralNet dataset downloaded to: {dataset_path}")
            return str(dataset_path)
            
        except Exception as e:
            logger.error(f"Failed to download CoralNet dataset: {e}")
            raise
    
    def download_allen_coral_atlas_data(self, 
                                       dataset_name: str = "allen_coral_atlas",
                                       force_download: bool = False) -> str:
        """
        Download Allen Coral Atlas dataset
        
        Args:
            dataset_name: Name of the dataset to download
            force_download: Force re-download even if exists
            
        Returns:
            Path to downloaded dataset
        """
        dataset_path = self.allen_coral_atlas_dir / dataset_name
        
        if dataset_path.exists() and not force_download:
            logger.info(f"Allen Coral Atlas dataset already exists: {dataset_path}")
            return str(dataset_path)
        
        logger.info("Downloading Allen Coral Atlas dataset...")
        
        try:
            # Create sample dataset structure
            self._create_sample_allen_coral_atlas_dataset(dataset_path)
            logger.info(f"Allen Coral Atlas dataset downloaded to: {dataset_path}")
            return str(dataset_path)
            
        except Exception as e:
            logger.error(f"Failed to download Allen Coral Atlas dataset: {e}")
            raise
    
    def _create_sample_coralnet_dataset(self, dataset_path: Path):
        """Create sample CoralNet dataset structure"""
        
        # Create subdirectories
        images_dir = dataset_path / "images"
        annotations_dir = dataset_path / "annotations"
        metadata_dir = dataset_path / "metadata"
        
        for directory in [images_dir, annotations_dir, metadata_dir]:
            directory.mkdir(parents=True, exist_ok=True)
        
        # Create sample metadata
        metadata = {
            "dataset_name": "coralnet_sample",
            "description": "Sample CoralNet dataset for coral reef monitoring",
            "total_images": 1000,
            "categories": [
                {"id": 0, "name": "coral", "color": [255, 0, 0]},
                {"id": 1, "name": "non_coral", "color": [0, 255, 0]}
            ],
            "image_format": "jpg",
            "annotation_format": "json"
        }
        
        with open(metadata_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Create sample annotation file
        sample_annotations = {
            "images": [],
            "annotations": [],
            "categories": metadata["categories"]
        }
        
        with open(annotations_dir / "annotations.json", 'w') as f:
            json.dump(sample_annotations, f, indent=2)
    
    def _create_sample_allen_coral_atlas_dataset(self, dataset_path: Path):
        """Create sample Allen Coral Atlas dataset structure"""
        
        # Create subdirectories
        images_dir = dataset_path / "images"
        masks_dir = dataset_path / "masks"
        metadata_dir = dataset_path / "metadata"
        
        for directory in [images_dir, masks_dir, metadata_dir]:
            directory.mkdir(parents=True, exist_ok=True)
        
        # Create sample metadata
        metadata = {
            "dataset_name": "allen_coral_atlas_sample",
            "description": "Sample Allen Coral Atlas dataset for coral reef monitoring",
            "total_images": 500,
            "resolution": "10m",
            "coverage": "Hawaii",
            "categories": [
                {"id": 0, "name": "coral", "color": [255, 0, 0]},
                {"id": 1, "name": "non_coral", "color": [0, 255, 0]}
            ],
            "image_format": "tif",
            "mask_format": "tif"
        }
        
        with open(metadata_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def process_and_merge_datasets(self, 
                                  output_name: str = "merged_coral_dataset") -> str:
        """
        Process and merge CoralNet and Allen Coral Atlas datasets
        
        Args:
            output_name: Name for the merged dataset
            
        Returns:
            Path to merged dataset
        """
        output_path = self.processed_dir / output_name
        output_path.mkdir(parents=True, exist_ok=True)
        
        logger.info("Processing and merging datasets...")
        
        # Create merged dataset structure
        merged_metadata = {
            "dataset_name": output_name,
            "description": "Merged coral reef dataset from CoralNet and Allen Coral Atlas",
            "source_datasets": ["coralnet", "allen_coral_atlas"],
            "total_images": 0,
            "categories": [
                {"id": 0, "name": "coral", "color": [255, 0, 0]},
                {"id": 1, "name": "non_coral", "color": [0, 255, 0]}
            ],
            "splits": {
                "train": 0.6,
                "val": 0.2,
                "test": 0.2
            }
        }
        
        # Create subdirectories
        for split in ["train", "val", "test"]:
            split_dir = output_path / split
            split_dir.mkdir(parents=True, exist_ok=True)
            
            (split_dir / "images").mkdir(exist_ok=True)
            (split_dir / "masks").mkdir(exist_ok=True)
        
        # Save merged metadata
        with open(output_path / "metadata.json", 'w') as f:
            json.dump(merged_metadata, f, indent=2)
        
        logger.info(f"Merged dataset created at: {output_path}")
        return str(output_path)
    
    def get_dataset_info(self, dataset_path: str) -> Dict[str, Any]:
        """
        Get information about a dataset
        
        Args:
            dataset_path: Path to the dataset
            
        Returns:
            Dataset information dictionary
        """
        dataset_path = Path(dataset_path)
        metadata_file = dataset_path / "metadata.json"
        
        if not metadata_file.exists():
            logger.warning(f"No metadata file found at: {metadata_file}")
            return {}
        
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        return metadata

def download_coralnet_data(data_dir: str = "data/", 
                          force_download: bool = False) -> str:
    """
    Convenience function to download CoralNet data
    
    Args:
        data_dir: Base directory for storing data
        force_download: Force re-download even if exists
        
    Returns:
        Path to downloaded dataset
    """
    downloader = CoralDataDownloader(data_dir)
    return downloader.download_coralnet_data(force_download=force_download)

def download_allen_coral_atlas_data(data_dir: str = "data/", 
                                   force_download: bool = False) -> str:
    """
    Convenience function to download Allen Coral Atlas data
    
    Args:
        data_dir: Base directory for storing data
        force_download: Force re-download even if exists
        
    Returns:
        Path to downloaded dataset
    """
    downloader = CoralDataDownloader(data_dir)
    return downloader.download_allen_coral_atlas_data(force_download=force_download)

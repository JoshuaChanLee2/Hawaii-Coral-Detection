# data/download_data.py
"""
Data download utilities for coral reef ecosystem management system
Automated dataset downloading and setup
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
import json
import yaml

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from data.data_utils import CoralDataDownloader, download_coralnet_data, download_allen_coral_atlas_data
from configs.config import Config

def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/download.log'),
            logging.StreamHandler()
        ]
    )

def download_all_datasets(data_dir: str = "data/", 
                         force_download: bool = False) -> Dict[str, str]:
    """
    Download all required datasets
    
    Args:
        data_dir: Base directory for storing datasets
        force_download: Force re-download even if exists
        
    Returns:
        Dictionary mapping dataset names to paths
    """
    logger = logging.getLogger(__name__)
    logger.info("Starting dataset download process...")
    
    # Initialize downloader
    downloader = CoralDataDownloader(data_dir)
    
    # Download datasets
    datasets = {}
    
    try:
        # Download CoralNet dataset
        logger.info("Downloading CoralNet dataset...")
        coralnet_path = downloader.download_coralnet_data(force_download=force_download)
        datasets['coralnet'] = coralnet_path
        logger.info(f"CoralNet dataset downloaded to: {coralnet_path}")
        
        # Download Allen Coral Atlas dataset
        logger.info("Downloading Allen Coral Atlas dataset...")
        allen_coral_atlas_path = downloader.download_allen_coral_atlas_data(force_download=force_download)
        datasets['allen_coral_atlas'] = allen_coral_atlas_path
        logger.info(f"Allen Coral Atlas dataset downloaded to: {allen_coral_atlas_path}")
        
        # Process and merge datasets
        logger.info("Processing and merging datasets...")
        merged_path = downloader.process_and_merge_datasets("merged_coral_dataset")
        datasets['merged'] = merged_path
        logger.info(f"Merged dataset created at: {merged_path}")
        
        # Save download summary
        summary = {
            'download_timestamp': str(Path().cwd()),
            'datasets': datasets,
            'force_download': force_download,
            'status': 'success'
        }
        
        summary_path = Path(data_dir) / "download_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info("Dataset download process completed successfully!")
        return datasets
        
    except Exception as e:
        logger.error(f"Dataset download failed: {e}")
        raise

def download_specific_dataset(dataset_name: str, 
                            data_dir: str = "data/", 
                            force_download: bool = False) -> str:
    """
    Download a specific dataset
    
    Args:
        dataset_name: Name of the dataset to download
        data_dir: Base directory for storing datasets
        force_download: Force re-download even if exists
        
    Returns:
        Path to downloaded dataset
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Downloading {dataset_name} dataset...")
    
    # Initialize downloader
    downloader = CoralDataDownloader(data_dir)
    
    try:
        if dataset_name.lower() == 'coralnet':
            path = downloader.download_coralnet_data(force_download=force_download)
        elif dataset_name.lower() == 'allen_coral_atlas':
            path = downloader.download_allen_coral_atlas_data(force_download=force_download)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        logger.info(f"{dataset_name} dataset downloaded to: {path}")
        return path
        
    except Exception as e:
        logger.error(f"Failed to download {dataset_name} dataset: {e}")
        raise

def setup_dataset_structure(data_dir: str = "data/") -> None:
    """
    Setup the dataset directory structure
    
    Args:
        data_dir: Base directory for datasets
    """
    logger = logging.getLogger(__name__)
    logger.info("Setting up dataset directory structure...")
    
    # Create main directories
    data_path = Path(data_dir)
    directories = [
        data_path / "coralnet",
        data_path / "allen_coral_atlas", 
        data_path / "processed",
        data_path / "raw",
        data_path / "cache",
        data_path / "logs"
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {directory}")
    
    # Create subdirectories for each dataset
    for dataset in ["coralnet", "allen_coral_atlas"]:
        dataset_dir = data_path / dataset
        subdirs = ["images", "annotations", "masks", "metadata"]
        
        for subdir in subdirs:
            subdir_path = dataset_dir / subdir
            subdir_path.mkdir(exist_ok=True)
            logger.info(f"Created subdirectory: {subdir_path}")
    
    # Create processed dataset structure
    processed_dir = data_path / "processed"
    for split in ["train", "val", "test"]:
        split_dir = processed_dir / split
        split_dir.mkdir(exist_ok=True)
        
        (split_dir / "images").mkdir(exist_ok=True)
        (split_dir / "masks").mkdir(exist_ok=True)
        
        logger.info(f"Created processed split directory: {split_dir}")
    
    logger.info("Dataset directory structure setup completed!")

def validate_datasets(data_dir: str = "data/") -> Dict[str, bool]:
    """
    Validate downloaded datasets
    
    Args:
        data_dir: Base directory for datasets
        
    Returns:
        Dictionary mapping dataset names to validation status
    """
    logger = logging.getLogger(__name__)
    logger.info("Validating datasets...")
    
    validation_results = {}
    data_path = Path(data_dir)
    
    # Check CoralNet dataset
    coralnet_path = data_path / "coralnet"
    coralnet_valid = (
        coralnet_path.exists() and
        (coralnet_path / "metadata" / "metadata.json").exists() and
        (coralnet_path / "images").exists()
    )
    validation_results['coralnet'] = coralnet_valid
    logger.info(f"CoralNet dataset validation: {'PASS' if coralnet_valid else 'FAIL'}")
    
    # Check Allen Coral Atlas dataset
    allen_coral_atlas_path = data_path / "allen_coral_atlas"
    allen_coral_atlas_valid = (
        allen_coral_atlas_path.exists() and
        (allen_coral_atlas_path / "metadata" / "metadata.json").exists() and
        (allen_coral_atlas_path / "images").exists()
    )
    validation_results['allen_coral_atlas'] = allen_coral_atlas_valid
    logger.info(f"Allen Coral Atlas dataset validation: {'PASS' if allen_coral_atlas_valid else 'FAIL'}")
    
    # Check merged dataset
    merged_path = data_path / "processed" / "merged_coral_dataset"
    merged_valid = (
        merged_path.exists() and
        (merged_path / "metadata.json").exists() and
        (merged_path / "train").exists() and
        (merged_path / "val").exists() and
        (merged_path / "test").exists()
    )
    validation_results['merged'] = merged_valid
    logger.info(f"Merged dataset validation: {'PASS' if merged_valid else 'FAIL'}")
    
    return validation_results

def create_sample_data(data_dir: str = "data/", 
                      num_samples: int = 100) -> None:
    """
    Create sample data for testing
    
    Args:
        data_dir: Base directory for datasets
        num_samples: Number of sample images to create
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Creating {num_samples} sample images...")
    
    import numpy as np
    from PIL import Image
    
    # Create sample data directory
    sample_dir = Path(data_dir) / "sample_data"
    sample_dir.mkdir(parents=True, exist_ok=True)
    
    # Create sample images
    for i in range(num_samples):
        # Generate random coral-like image
        image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        
        # Add some structure to make it look more like coral
        center_x, center_y = 256, 256
        y, x = np.ogrid[:512, :512]
        mask = (x - center_x)**2 + (y - center_y)**2 < 100**2
        image[mask] = [255, 100, 100]  # Coral-like color
        
        # Save image
        image_path = sample_dir / f"sample_{i:04d}.jpg"
        Image.fromarray(image).save(image_path)
        
        # Create corresponding mask
        mask_image = np.zeros((512, 512), dtype=np.uint8)
        mask_image[mask] = 1
        mask_path = sample_dir / f"sample_{i:04d}_mask.png"
        Image.fromarray(mask_image * 255).save(mask_path)
    
    logger.info(f"Sample data created in: {sample_dir}")

def main():
    """Main function for command-line interface"""
    parser = argparse.ArgumentParser(description='Download coral reef datasets')
    
    # Main command
    parser.add_argument('command', choices=['download', 'setup', 'validate', 'sample'],
                       help='Command to execute')
    
    # Dataset selection
    parser.add_argument('--dataset', type=str, choices=['coralnet', 'allen_coral_atlas', 'all'],
                       default='all', help='Dataset to download')
    
    # Options
    parser.add_argument('--data-dir', type=str, default='data/',
                       help='Base directory for datasets')
    parser.add_argument('--force', action='store_true',
                       help='Force re-download even if exists')
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    parser.add_argument('--num-samples', type=int, default=100,
                       help='Number of sample images to create')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    try:
        if args.command == 'download':
            if args.dataset == 'all':
                datasets = download_all_datasets(args.data_dir, args.force)
                logger.info("All datasets downloaded successfully!")
            else:
                path = download_specific_dataset(args.dataset, args.data_dir, args.force)
                logger.info(f"{args.dataset} dataset downloaded to: {path}")
        
        elif args.command == 'setup':
            setup_dataset_structure(args.data_dir)
            logger.info("Dataset structure setup completed!")
        
        elif args.command == 'validate':
            results = validate_datasets(args.data_dir)
            all_valid = all(results.values())
            logger.info(f"Dataset validation: {'PASS' if all_valid else 'FAIL'}")
            if not all_valid:
                sys.exit(1)
        
        elif args.command == 'sample':
            create_sample_data(args.data_dir, args.num_samples)
            logger.info("Sample data creation completed!")
    
    except Exception as e:
        logger.error(f"Command failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

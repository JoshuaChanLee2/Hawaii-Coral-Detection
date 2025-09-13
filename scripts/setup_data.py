# scripts/setup_data.py
"""
Data setup script for coral reef ecosystem management system
Dataset download and preparation
"""

#!/usr/bin/env python3

import argparse
import sys
import os
import logging
from pathlib import Path
from typing import Optional

# Add project root to Python path
sys.path.append(str(Path(__file__).parent.parent))

from data.download_data import (
    download_all_datasets, 
    download_specific_dataset,
    setup_dataset_structure,
    validate_datasets,
    create_sample_data
)

def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration"""
    
    # Create logs directory
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / 'data_setup.log'),
            logging.StreamHandler()
        ]
    )

def main():
    """Main data setup function"""
    
    parser = argparse.ArgumentParser(
        description='Coral reef ecosystem management system data setup',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Command selection
    parser.add_argument('command', 
                       choices=['download', 'setup', 'validate', 'sample'],
                       help='Command to execute')
    
    # Dataset selection
    parser.add_argument('--dataset', type=str, 
                       choices=['coralnet', 'allen_coral_atlas', 'all'],
                       default='all', 
                       help='Dataset to download')
    
    # Options
    parser.add_argument('--data-dir', type=str, default='data/',
                       help='Base directory for datasets')
    parser.add_argument('--force', action='store_true',
                       help='Force re-download even if exists')
    parser.add_argument('--num-samples', type=int, default=100,
                       help='Number of sample images to create')
    
    # Logging
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    try:
        if args.command == 'download':
            # Download datasets
            if args.dataset == 'all':
                logger.info("Downloading all datasets...")
                datasets = download_all_datasets(args.data_dir, args.force)
                logger.info("All datasets downloaded successfully!")
                for name, path in datasets.items():
                    logger.info(f"  {name}: {path}")
            else:
                logger.info(f"Downloading {args.dataset} dataset...")
                path = download_specific_dataset(args.dataset, args.data_dir, args.force)
                logger.info(f"{args.dataset} dataset downloaded to: {path}")
        
        elif args.command == 'setup':
            # Setup dataset structure
            logger.info("Setting up dataset directory structure...")
            setup_dataset_structure(args.data_dir)
            logger.info("Dataset structure setup completed!")
        
        elif args.command == 'validate':
            # Validate datasets
            logger.info("Validating datasets...")
            results = validate_datasets(args.data_dir)
            
            all_valid = all(results.values())
            logger.info(f"Dataset validation: {'PASS' if all_valid else 'FAIL'}")
            
            for dataset, valid in results.items():
                status = "PASS" if valid else "FAIL"
                logger.info(f"  {dataset}: {status}")
            
            if not all_valid:
                sys.exit(1)
        
        elif args.command == 'sample':
            # Create sample data
            logger.info(f"Creating {args.num_samples} sample images...")
            create_sample_data(args.data_dir, args.num_samples)
            logger.info("Sample data creation completed!")
        
        logger.info("Data setup command completed successfully!")
        
    except Exception as e:
        logger.error(f"Data setup failed: {e}")
        raise

if __name__ == "__main__":
    main()

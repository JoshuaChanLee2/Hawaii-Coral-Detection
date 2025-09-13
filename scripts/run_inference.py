# scripts/run_inference.py
"""
Inference script for coral reef ecosystem management system
Real-time coral reef monitoring and analysis
"""

#!/usr/bin/env python3

import argparse
import sys
import os
import logging
from pathlib import Path
from typing import List, Tuple, Optional

# Add project root to Python path
sys.path.append(str(Path(__file__).parent.parent))

from inference.inference_pipeline import InferencePipeline

def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration"""
    
    # Create logs directory
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / 'inference.log'),
            logging.StreamHandler()
        ]
    )

def load_coordinates(file_path: str) -> List[Tuple[float, float]]:
    """Load coordinates from file"""
    
    coordinates = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                parts = line.split(',')
                if len(parts) >= 2:
                    try:
                        lat, lon = float(parts[0]), float(parts[1])
                        coordinates.append((lat, lon))
                    except ValueError:
                        logging.warning(f"Invalid coordinate line: {line}")
    
    return coordinates

def main():
    """Main inference function"""
    
    parser = argparse.ArgumentParser(
        description='Coral reef ecosystem management system inference',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Mode selection
    parser.add_argument('--mode', type=str, required=True,
                       choices=['single', 'batch', 'coral_reefs', 'monitor'],
                       help='Inference mode: single(단일), batch(배치), coral_reefs(산호초), monitor(모니터링)')
    
    # Configuration
    parser.add_argument('--config', type=str, default='configs/inference_config.yaml',
                       help='Path to inference configuration file')
    
    # Single location inference
    parser.add_argument('--lat', type=float, 
                       help='Latitude for single location inference')
    parser.add_argument('--lon', type=float, 
                       help='Longitude for single location inference')
    parser.add_argument('--zoom', type=int, default=18, 
                       help='Zoom level for satellite imagery')
    parser.add_argument('--size', type=int, nargs=2, default=[640, 640], 
                       help='Image size [width, height]')
    
    # Batch inference
    parser.add_argument('--coordinates', type=str, 
                       help='Path to coordinates file for batch inference')
    
    # Output configuration
    parser.add_argument('--output', type=str, default='results/inference',
                       help='Output directory for results')
    parser.add_argument('--save', action='store_true', default=True,
                       help='Save inference results')
    
    # Monitoring configuration
    parser.add_argument('--update-interval', type=int, default=3600,
                       help='Update interval for continuous monitoring (seconds)')
    
    # Logging
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    try:
        # Initialize inference pipeline
        logger.info("Initializing inference pipeline...")
        pipeline = InferencePipeline(args.config)
        
        if args.mode == 'single':
            # Single location inference
            if args.lat is None or args.lon is None:
                logger.error("Single mode requires --lat and --lon arguments")
                return
            
            center = (args.lat, args.lon)
            size = tuple(args.size)
            
            logger.info(f"Starting single location inference: {center}")
            result = pipeline.run_single_inference(center, args.zoom, size)
            
            if args.save:
                pipeline.save_results(result, args.output)
            
            logger.info("Single location inference completed")
            
            # Print results summary
            if 'results' in result:
                results = result['results']
                if 'health_score' in results:
                    logger.info(f"Health score: {results['health_score']:.3f}")
                if 'change_score' in results:
                    logger.info(f"Change score: {results['change_score']:.3f}")
        
        elif args.mode == 'batch':
            # Batch inference
            if args.coordinates is None:
                logger.error("Batch mode requires --coordinates argument")
                return
            
            # Load coordinates
            coordinates = load_coordinates(args.coordinates)
            size = tuple(args.size)
            
            logger.info(f"Starting batch inference: {len(coordinates)} locations")
            results = pipeline.run_batch_inference(coordinates, args.zoom, size)
            
            if args.save:
                pipeline.save_results(results, args.output)
            
            logger.info("Batch inference completed")
        
        elif args.mode == 'coral_reefs':
            # Coral reef monitoring
            size = tuple(args.size)
            
            logger.info("Starting coral reef monitoring...")
            results = pipeline.run_coral_reef_monitoring(args.zoom, size)
            
            if args.save:
                pipeline.save_results(results, args.output)
            
            logger.info("Coral reef monitoring completed")
            
            # Print summary
            for area_name, area_results in results.items():
                if 'results' in area_results:
                    health_score = area_results['results'].get('health_score', 'N/A')
                    logger.info(f"{area_name}: Health score = {health_score}")
        
        elif args.mode == 'monitor':
            # Continuous monitoring
            size = tuple(args.size)
            
            logger.info(f"Starting continuous monitoring (interval: {args.update_interval}s)")
            logger.info("Press Ctrl+C to stop monitoring")
            
            try:
                pipeline.run_continuous_monitoring(
                    update_interval=args.update_interval,
                    zoom=args.zoom,
                    size=size
                )
            except KeyboardInterrupt:
                logger.info("Continuous monitoring stopped by user")
    
    except Exception as e:
        logger.error(f"Inference failed: {e}")
        raise

if __name__ == "__main__":
    main()

# scripts/evaluate.py
"""
Evaluation script for coral reef ecosystem management system
Model evaluation and performance analysis
"""

#!/usr/bin/env python3

import argparse
import sys
import os
import logging
from pathlib import Path
from typing import Dict, Any, Optional

# Add project root to Python path
sys.path.append(str(Path(__file__).parent.parent))

from experiments.evaluation import ModelEvaluator, evaluate_model
from models.model_builder import ModelBuilder
from data.coral_dataset import CoralDataset, create_dataloader
from configs.config import Config
import torch

def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None):
    """Setup logging configuration"""
    
    # Create logs directory
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    # Setup handlers
    handlers = [logging.StreamHandler()]
    
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    else:
        handlers.append(logging.FileHandler(log_dir / "evaluation.log"))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )

def main():
    """Main evaluation function"""
    
    parser = argparse.ArgumentParser(
        description='Coral reef ecosystem management system evaluation',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model configuration
    parser.add_argument('--model-path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--model-type', type=str, default='unet',
                       choices=['unet', 'unet_plus_plus', 'siamese_cnn', 'cnn_regression'],
                       help='Type of model to evaluate')
    parser.add_argument('--task-type', type=str, default='segmentation',
                       choices=['segmentation', 'classification', 'regression'],
                       help='Type of task')
    
    # Data configuration
    parser.add_argument('--data-dir', type=str, default='data/',
                       help='Directory containing the dataset')
    parser.add_argument('--split', type=str, default='test',
                       choices=['train', 'val', 'test'],
                       help='Dataset split to evaluate on')
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Batch size for evaluation')
    parser.add_argument('--image-size', type=int, default=512,
                       help='Image size for evaluation')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of worker processes for data loading')
    
    # Model parameters
    parser.add_argument('--input-channels', type=int, default=3,
                       help='Number of input channels')
    parser.add_argument('--num-classes', type=int, default=2,
                       help='Number of output classes')
    parser.add_argument('--dropout', type=float, default=0.2,
                       help='Dropout rate')
    
    # Device configuration
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cuda', 'cpu'],
                       help='Device to use for evaluation')
    
    # Output configuration
    parser.add_argument('--output-dir', type=str, default='results/evaluation/',
                       help='Output directory for evaluation results')
    parser.add_argument('--save-predictions', action='store_true', default=True,
                       help='Save model predictions')
    parser.add_argument('--save-visualizations', action='store_true', default=True,
                       help='Save visualization results')
    
    # Logging
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    parser.add_argument('--log-file', type=str,
                       help='Custom log file path')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level, args.log_file)
    logger = logging.getLogger(__name__)
    
    try:
        # Determine device
        if args.device == 'auto':
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            device = torch.device(args.device)
        
        logger.info(f"Using device: {device}")
        
        # Create model configuration
        model_config = {
            'input_channels': args.input_channels,
            'num_classes': args.num_classes,
            'dropout': args.dropout
        }
        
        # Add model-specific parameters
        if args.model_type in ['unet', 'unet_plus_plus']:
            model_config.update({
                'filters': [64, 128, 256, 512, 1024],
                'use_batch_norm': True,
                'activation': 'relu'
            })
        elif args.model_type == 'siamese_cnn':
            model_config.update({
                'backbone': 'resnet18',
                'embedding_dim': 256,
                'use_pretrained': True
            })
        elif args.model_type == 'cnn_regression':
            model_config.update({
                'backbone': 'resnet18',
                'use_pretrained': True
            })
        
        # Create model
        logger.info(f"Creating {args.model_type} model...")
        model_builder = ModelBuilder()
        model = model_builder.create_model_from_checkpoint(
            model_type=args.model_type,
            config=model_config,
            checkpoint_path=args.model_path,
            device=device
        )
        
        # Create dataset and dataloader
        logger.info(f"Loading {args.split} dataset...")
        dataset = CoralDataset(
            data_dir=args.data_dir,
            split=args.split,
            task_type=args.task_type,
            image_size=(args.image_size, args.image_size),
            preprocessing_mode='full',
            augment=False
        )
        
        dataloader = create_dataloader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers
        )
        
        logger.info(f"Dataset loaded: {len(dataset)} samples")
        
        # Create evaluator
        evaluator = ModelEvaluator(model, device, args.task_type)
        
        # Run evaluation
        logger.info("Starting model evaluation...")
        results = evaluator.evaluate_model(
            data_loader=dataloader,
            save_predictions=args.save_predictions,
            save_visualizations=args.save_visualizations,
            output_dir=args.output_dir
        )
        
        # Print results
        logger.info("Evaluation completed!")
        logger.info("Results summary:")
        
        if 'overall_metrics' in results:
            for metric, value in results['overall_metrics'].items():
                if isinstance(value, dict) and 'mean' in value:
                    logger.info(f"  {metric}: {value['mean']:.4f} ± {value['std']:.4f}")
                else:
                    logger.info(f"  {metric}: {value}")
        
        logger.info(f"Results saved to: {args.output_dir}")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise

if __name__ == "__main__":
    main()

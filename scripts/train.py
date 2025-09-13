#!/usr/bin/env python3
"""
Training script for coral reef ecosystem management system
Automated model training and evaluation
"""

import argparse
import sys
import os
import logging
from pathlib import Path
from typing import Dict, Any, Optional

# Add project root to Python path
sys.path.append(str(Path(__file__).parent.parent))

from experiments.training_pipeline import TrainingPipeline, create_experiment_config
from configs.config import Config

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
        handlers.append(logging.FileHandler(log_dir / "training.log"))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )

def main():
    """Main training function"""
    
    parser = argparse.ArgumentParser(
        description='Coral reef ecosystem management system training',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Configuration
    parser.add_argument('--config', type=str, 
                       help='Path to configuration file (YAML or JSON)')
    parser.add_argument('--model-type', type=str, default='unet',
                       choices=['unet', 'unet_plus_plus', 'siamese_cnn', 'cnn_regression'],
                       help='Type of model to train')
    parser.add_argument('--task-type', type=str, default='segmentation',
                       choices=['segmentation', 'classification', 'regression'],
                       help='Type of task')
    
    # Data configuration
    parser.add_argument('--data-dir', type=str, default='data/',
                       help='Directory containing the dataset')
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Batch size for training')
    parser.add_argument('--image-size', type=int, default=512,
                       help='Image size for training')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of worker processes for data loading')
    
    # Training configuration
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--learning-rate', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-5,
                       help='Weight decay for regularization')
    parser.add_argument('--optimizer', type=str, default='adam',
                       choices=['adam', 'sgd', 'adamw'],
                       help='Optimizer to use')
    parser.add_argument('--scheduler', type=str, default='cosine',
                       choices=['cosine', 'step', 'plateau'],
                       help='Learning rate scheduler')
    
    # Model configuration
    parser.add_argument('--input-channels', type=int, default=3,
                       help='Number of input channels')
    parser.add_argument('--num-classes', type=int, default=2,
                       help='Number of output classes')
    parser.add_argument('--dropout', type=float, default=0.2,
                       help='Dropout rate')
    parser.add_argument('--use-batch-norm', action='store_true', default=True,
                       help='Use batch normalization')
    
    # Loss configuration
    parser.add_argument('--loss-type', type=str, default='combined',
                       choices=['cross_entropy', 'dice', 'focal', 'combined'],
                       help='Loss function type')
    
    # Device and performance
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cuda', 'cpu'],
                       help='Device to use for training')
    parser.add_argument('--mixed-precision', action='store_true',
                       help='Use mixed precision training')
    
    # Logging and output
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    parser.add_argument('--log-file', type=str,
                       help='Custom log file path')
    parser.add_argument('--output-dir', type=str, default='experiments/logs/',
                       help='Output directory for results')
    parser.add_argument('--save-checkpoints', action='store_true', default=True,
                       help='Save model checkpoints')
    parser.add_argument('--checkpoint-interval', type=int, default=10,
                       help='Checkpoint saving interval (epochs)')
    
    # Early stopping
    parser.add_argument('--early-stopping', action='store_true', default=True,
                       help='Enable early stopping')
    parser.add_argument('--patience', type=int, default=20,
                       help='Early stopping patience')
    parser.add_argument('--min-delta', type=float, default=0.001,
                       help='Early stopping minimum delta')
    
    # Resume training
    parser.add_argument('--resume', type=str,
                       help='Path to checkpoint to resume training from')
    parser.add_argument('--pretrained', type=str,
                       help='Path to pretrained model weights')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level, args.log_file)
    logger = logging.getLogger(__name__)
    
    try:
        # Determine device
        if args.device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            device = args.device
        
        logger.info(f"Using device: {device}")
        
        # Create configuration
        if args.config:
            config = None  # Will be loaded from file
        else:
            config = create_experiment_config(
                model_type=args.model_type,
                task_type=args.task_type,
                data_dir=args.data_dir,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                batch_size=args.batch_size
            )
            
            # Update configuration with command line arguments
            config['data'].update({
                'image_size': args.image_size,
                'batch_size': args.batch_size,
                'num_workers': args.num_workers
            })
            
            config['model'].update({
                'input_channels': args.input_channels,
                'num_classes': args.num_classes,
                'dropout': args.dropout,
                'use_batch_norm': args.use_batch_norm
            })
            
            config['training'].update({
                'epochs': args.epochs,
                'learning_rate': args.learning_rate,
                'weight_decay': args.weight_decay,
                'optimizer': args.optimizer,
                'scheduler': args.scheduler,
                'early_stopping': {
                    'enabled': args.early_stopping,
                    'patience': args.patience,
                    'min_delta': args.min_delta
                }
            })
            
            config['loss']['type'] = args.loss_type
            config['device'] = device
            config['logging'].update({
                'save_checkpoints': args.save_checkpoints,
                'checkpoint_interval': args.checkpoint_interval
            })
        
        # Initialize training pipeline
        pipeline = TrainingPipeline(config_path=args.config, config_dict=config)
        
        # Load pretrained weights if specified
        if args.pretrained:
            logger.info(f"Loading pretrained weights from: {args.pretrained}")
            # This would be implemented in the pipeline
            # pipeline.load_pretrained_weights(args.pretrained)
        
        # Resume training if specified
        if args.resume:
            logger.info(f"Resuming training from: {args.resume}")
            # This would be implemented in the pipeline
            # pipeline.resume_training(args.resume)
        
        # Run training
        logger.info("Starting training pipeline...")
        results = pipeline.run_full_pipeline()
        
        logger.info("Training completed successfully!")
        logger.info(f"Results saved to: {results['experiment_dir']}")
        
        # Print summary
        if 'evaluation' in results:
            eval_results = results['evaluation']
            if 'overall_metrics' in eval_results:
                logger.info("Final evaluation metrics:")
                for metric, value in eval_results['overall_metrics'].items():
                    if isinstance(value, dict) and 'mean' in value:
                        logger.info(f"  {metric}: {value['mean']:.4f}")
                    else:
                        logger.info(f"  {metric}: {value}")
        
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise

if __name__ == "__main__":
    import torch
    main()

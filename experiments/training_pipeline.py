# experiments/training_pipeline.py
"""
Training pipeline for coral reef ecosystem management system
Automated model training and evaluation
"""

import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional
import json
from datetime import datetime
import logging
from pathlib import Path

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.model_builder import ModelBuilder, create_model
from models.unet import UNet
from models.unet_plus_plus import UNetPlusPlus
from models.siamese_cnn import SiameseCNN
from models.cnn_regression import CNNRegression
from utils.trainer import create_trainer
from utils.optimizers import get_optimizer, get_scheduler
from utils.losses import get_loss_function
from utils.metrics import SegmentationMetrics, ClassificationMetrics, RegressionMetrics
from data.coral_dataset import CoralDataset, create_dataloader
from configs.config import Config

logger = logging.getLogger(__name__)

class TrainingPipeline:
    """
    Training pipeline for coral reef ecosystem management system
    
    This class provides a comprehensive training pipeline that handles
    model training, validation, and evaluation for coral reef monitoring.
    """
    
    def __init__(self, config_path: Optional[str] = None, config_dict: Optional[Dict[str, Any]] = None):
        """
        Initialize the training pipeline
        
        Args:
            config_path: Path to configuration file
            config_dict: Configuration dictionary
        """
        self.config = self._load_config(config_path, config_dict)
        self.device = torch.device(self.config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        
        # Initialize components
        self.model = None
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        self.trainer = None
        
        # Create experiment directory
        self.experiment_dir = self._create_experiment_directory()
        
        logger.info(f"Training pipeline initialized with device: {self.device}")
    
    def _load_config(self, config_path: Optional[str], config_dict: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Load configuration from file or dictionary"""
        
        if config_dict is not None:
            return config_dict
        
        if config_path is None:
            return self._get_default_config()
        
        with open(config_path, 'r', encoding='utf-8') as f:
            if config_path.endswith('.yaml') or config_path.endswith('.yml'):
                config = yaml.safe_load(f)
            else:
                config = json.load(f)
        
        return config
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        
        return {
            'data': {
                'dataset_name': 'coral_reef_dataset',
                'data_dir': 'data/',
                'train_split': 0.6,
                'val_split': 0.2,
                'test_split': 0.2,
                'image_size': 512,
                'batch_size': 8,
                'num_workers': 4,
                'preprocessing_mode': 'full'
            },
            'model': {
                'type': 'unet',
                'input_channels': 3,
                'num_classes': 2,
                'filters': [64, 128, 256, 512, 1024],
                'dropout': 0.2,
                'use_batch_norm': True,
                'activation': 'relu'
            },
            'training': {
                'epochs': 100,
                'learning_rate': 1e-4,
                'weight_decay': 1e-5,
                'optimizer': 'adam',
                'scheduler': 'cosine',
                'early_stopping': {
                    'enabled': True,
                    'patience': 20,
                    'min_delta': 0.001
                }
            },
            'loss': {
                'type': 'combined',
                'weights': {
                    'cross_entropy': 0.5,
                    'dice': 0.5
                }
            },
            'evaluation': {
                'metrics': ['iou', 'f1_score', 'precision', 'recall', 'dice'],
                'save_predictions': True,
                'save_visualizations': True
            },
            'logging': {
                'log_dir': 'experiments/logs/',
                'save_checkpoints': True,
                'checkpoint_interval': 10,
                'tensorboard': True
            },
            'device': 'cuda' if torch.cuda.is_available() else 'cpu'
        }
    
    def _create_experiment_directory(self) -> Path:
        """Create experiment directory with timestamp"""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_name = f"experiment_{timestamp}"
        experiment_dir = Path(self.config['logging']['log_dir']) / experiment_name
        experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Save configuration
        config_path = experiment_dir / "config.yaml"
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"Experiment directory created: {experiment_dir}")
        return experiment_dir
    
    def setup_data(self) -> None:
        """Setup data loaders"""
        
        logger.info("Setting up data loaders...")
        
        # Create datasets
        train_dataset = CoralDataset(
            data_dir=self.config['data']['data_dir'],
            split='train',
            task_type='segmentation',
            image_size=(self.config['data']['image_size'], self.config['data']['image_size']),
            preprocessing_mode=self.config['data']['preprocessing_mode'],
            augment=True
        )
        
        val_dataset = CoralDataset(
            data_dir=self.config['data']['data_dir'],
            split='val',
            task_type='segmentation',
            image_size=(self.config['data']['image_size'], self.config['data']['image_size']),
            preprocessing_mode=self.config['data']['preprocessing_mode'],
            augment=False
        )
        
        test_dataset = CoralDataset(
            data_dir=self.config['data']['data_dir'],
            split='test',
            task_type='segmentation',
            image_size=(self.config['data']['image_size'], self.config['data']['image_size']),
            preprocessing_mode=self.config['data']['preprocessing_mode'],
            augment=False
        )
        
        # Create data loaders
        self.train_loader = create_dataloader(
            train_dataset,
            batch_size=self.config['data']['batch_size'],
            shuffle=True,
            num_workers=self.config['data']['num_workers']
        )
        
        self.val_loader = create_dataloader(
            val_dataset,
            batch_size=self.config['data']['batch_size'],
            shuffle=False,
            num_workers=self.config['data']['num_workers']
        )
        
        self.test_loader = create_dataloader(
            test_dataset,
            batch_size=self.config['data']['batch_size'],
            shuffle=False,
            num_workers=self.config['data']['num_workers']
        )
        
        logger.info(f"Data loaders created - Train: {len(self.train_loader)}, Val: {len(self.val_loader)}, Test: {len(self.test_loader)}")
    
    def setup_model(self) -> None:
        """Setup model"""
        
        logger.info("Setting up model...")
        
        model_config = self.config['model']
        model_type = model_config['type']
        
        # Create model
        if model_type == 'unet':
            self.model = UNet(
                input_channels=model_config['input_channels'],
                num_classes=model_config['num_classes'],
                filters=model_config['filters'],
                dropout=model_config['dropout'],
                use_batch_norm=model_config['use_batch_norm'],
                activation=model_config['activation']
            )
        elif model_type == 'unet_plus_plus':
            self.model = UNetPlusPlus(
                input_channels=model_config['input_channels'],
                num_classes=model_config['num_classes'],
                filters=model_config['filters'],
                dropout=model_config['dropout'],
                use_batch_norm=model_config['use_batch_norm'],
                activation=model_config['activation']
            )
        elif model_type == 'siamese_cnn':
            self.model = SiameseCNN(
                input_channels=model_config['input_channels'],
                num_classes=model_config['num_classes'],
                backbone='resnet18',
                dropout=model_config['dropout']
            )
        elif model_type == 'cnn_regression':
            self.model = CNNRegression(
                input_channels=model_config['input_channels'],
                num_classes=1,
                backbone='resnet18',
                dropout=model_config['dropout']
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.model.to(self.device)
        logger.info(f"Model created: {model_type}")
    
    def setup_trainer(self) -> None:
        """Setup trainer"""
        
        logger.info("Setting up trainer...")
        
        # Get optimizer
        optimizer = get_optimizer(
            self.model,
            optimizer_name=self.config['training']['optimizer'],
            learning_rate=self.config['training']['learning_rate'],
            weight_decay=self.config['training']['weight_decay']
        )
        
        # Get scheduler
        scheduler = get_scheduler(
            optimizer,
            scheduler_name=self.config['training']['scheduler'],
            epochs=self.config['training']['epochs']
        )
        
        # Get loss function
        loss_function = get_loss_function(
            loss_type=self.config['loss']['type'],
            num_classes=self.config['model']['num_classes'],
            weights=self.config['loss'].get('weights', None)
        )
        
        # Create trainer
        self.trainer = create_trainer(
            model=self.model,
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_function=loss_function,
            device=self.device,
            experiment_dir=self.experiment_dir,
            config=self.config
        )
        
        logger.info("Trainer setup completed")
    
    def train(self) -> Dict[str, Any]:
        """Train the model"""
        
        logger.info("Starting training...")
        
        if self.trainer is None:
            raise RuntimeError("Trainer not setup. Call setup_trainer() first.")
        
        # Train the model
        results = self.trainer.train(
            epochs=self.config['training']['epochs'],
            early_stopping=self.config['training']['early_stopping']
        )
        
        logger.info("Training completed!")
        return results
    
    def evaluate(self) -> Dict[str, Any]:
        """Evaluate the model"""
        
        logger.info("Starting evaluation...")
        
        if self.trainer is None:
            raise RuntimeError("Trainer not setup. Call setup_trainer() first.")
        
        # Evaluate the model
        results = self.trainer.evaluate(self.test_loader)
        
        logger.info("Evaluation completed!")
        return results
    
    def run_full_pipeline(self) -> Dict[str, Any]:
        """Run the complete training and evaluation pipeline"""
        
        logger.info("Running full training pipeline...")
        
        # Setup all components
        self.setup_data()
        self.setup_model()
        self.setup_trainer()
        
        # Train the model
        training_results = self.train()
        
        # Evaluate the model
        evaluation_results = self.evaluate()
        
        # Combine results
        results = {
            'training': training_results,
            'evaluation': evaluation_results,
            'config': self.config,
            'experiment_dir': str(self.experiment_dir)
        }
        
        # Save results
        results_path = self.experiment_dir / "results.json"
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Full pipeline completed! Results saved to: {results_path}")
        return results

def create_experiment_config(model_type: str = 'unet',
                           task_type: str = 'segmentation',
                           data_dir: str = 'data/',
                           epochs: int = 100,
                           learning_rate: float = 1e-4,
                           batch_size: int = 8) -> Dict[str, Any]:
    """
    Create experiment configuration
    
    Args:
        model_type: Type of model to train
        task_type: Type of task (segmentation, classification, regression)
        data_dir: Directory containing the dataset
        epochs: Number of training epochs
        learning_rate: Learning rate
        batch_size: Batch size
        
    Returns:
        Configuration dictionary
    """
    
    config = {
        'data': {
            'dataset_name': 'coral_reef_dataset',
            'data_dir': data_dir,
            'train_split': 0.6,
            'val_split': 0.2,
            'test_split': 0.2,
            'image_size': 512,
            'batch_size': batch_size,
            'num_workers': 4,
            'preprocessing_mode': 'full'
        },
        'model': {
            'type': model_type,
            'input_channels': 3,
            'num_classes': 2 if task_type == 'segmentation' else 1,
            'filters': [64, 128, 256, 512, 1024],
            'dropout': 0.2,
            'use_batch_norm': True,
            'activation': 'relu'
        },
        'training': {
            'epochs': epochs,
            'learning_rate': learning_rate,
            'weight_decay': 1e-5,
            'optimizer': 'adam',
            'scheduler': 'cosine',
            'early_stopping': {
                'enabled': True,
                'patience': 20,
                'min_delta': 0.001
            }
        },
        'loss': {
            'type': 'combined',
            'weights': {
                'cross_entropy': 0.5,
                'dice': 0.5
            }
        },
        'evaluation': {
            'metrics': ['iou', 'f1_score', 'precision', 'recall', 'dice'],
            'save_predictions': True,
            'save_visualizations': True
        },
        'logging': {
            'log_dir': 'experiments/logs/',
            'save_checkpoints': True,
            'checkpoint_interval': 10,
            'tensorboard': True
        },
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    return config

def main():
    """Main function for command-line interface"""
    
    parser = argparse.ArgumentParser(description='Coral reef ecosystem management training pipeline')
    
    # Configuration
    parser.add_argument('--config', type=str, help='Path to configuration file')
    parser.add_argument('--model-type', type=str, default='unet',
                       choices=['unet', 'unet_plus_plus', 'siamese_cnn', 'cnn_regression'],
                       help='Type of model to train')
    parser.add_argument('--task-type', type=str, default='segmentation',
                       choices=['segmentation', 'classification', 'regression'],
                       help='Type of task')
    
    # Data
    parser.add_argument('--data-dir', type=str, default='data/',
                       help='Directory containing the dataset')
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Batch size for training')
    
    # Training
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--learning-rate', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--optimizer', type=str, default='adam',
                       choices=['adam', 'sgd', 'adamw'],
                       help='Optimizer to use')
    
    # Other
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cuda', 'cpu'],
                       help='Device to use for training')
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    try:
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
        
        # Initialize pipeline
        pipeline = TrainingPipeline(config_path=args.config, config_dict=config)
        
        # Run training
        results = pipeline.run_full_pipeline()
        
        logger.info("Training pipeline completed successfully!")
        
    except Exception as e:
        logger.error(f"Training pipeline failed: {e}")
        raise

if __name__ == "__main__":
    main()

# utils/trainer.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import os
import time
from typing import Dict, List, Optional, Tuple, Any
from tqdm import tqdm
import numpy as np

from .metrics import SegmentationMetrics, ClassificationMetrics, RegressionMetrics, MetricTracker
from .losses import get_loss_function

class BaseTrainer:
    """Base trainer class"""
    
    def __init__(self, 
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 criterion: nn.Module,
                 optimizer: optim.Optimizer,
                 scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
                 device: torch.device = None,
                 save_dir: str = "experiments/",
                 experiment_name: str = "experiment",
                 log_interval: int = 10):
        
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.log_interval = log_interval
        
        # Set paths
        self.save_dir = os.path.join(save_dir, experiment_name)
        self.model_dir = os.path.join(self.save_dir, "models")
        self.log_dir = os.path.join(self.save_dir, "logs")
        
        # Create directories
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # TensorBoard writer
        self.writer = SummaryWriter(self.log_dir)
        
        # Move model to device
        self.model.to(self.device)
        
        # Training status
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.best_val_metric = 0.0
        
        # Metric trackers
        self.train_metrics = MetricTracker(['loss'])
        self.val_metrics = MetricTracker(['loss'])
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        self.train_metrics.reset()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1} [Train]")
        
        for batch_idx, batch in enumerate(pbar):
            # Prepare batch data
            inputs, targets = self._prepare_batch(batch)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self._compute_loss(outputs, targets)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Update metrics
            self.train_metrics.update(loss=loss.item())
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Avg Loss': f'{self.train_metrics.compute_average()["loss"]:.4f}'
            })
            
            # Log to TensorBoard
            if batch_idx % self.log_interval == 0:
                global_step = self.current_epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('Train/Loss', loss.item(), global_step)
        
        return self.train_metrics.compute_average()
    
    def validate_epoch(self) -> Dict[str, float]:
        """Validate for one epoch"""
        self.model.eval()
        self.val_metrics.reset()
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch+1} [Val]")
            
            for batch_idx, batch in enumerate(pbar):
                # Prepare batch data
                inputs, targets = self._prepare_batch(batch)
                
                # Forward pass
                outputs = self.model(inputs)
                loss = self._compute_loss(outputs, targets)
                
                # Update metrics
                self.val_metrics.update(loss=loss.item())
                
                # Update progress bar
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Avg Loss': f'{self.val_metrics.compute_average()["loss"]:.4f}'
                })
        
        return self.val_metrics.compute_average()
    
    def _prepare_batch(self, batch: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        """Move batch data to the device"""
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            inputs, targets = batch
            return inputs.to(self.device), targets.to(self.device)
        else:
            raise ValueError("Batch should be a tuple/list of (inputs, targets)")
    
    def _compute_loss(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute loss"""
        return self.criterion(outputs, targets)
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save a checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_val_metric': self.best_val_metric
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(self.model_dir, f'checkpoint_epoch_{epoch}.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # Save the best model
        if is_best:
            best_path = os.path.join(self.model_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"Best model saved at epoch {epoch}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load a checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.best_val_metric = checkpoint['best_val_metric']
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print(f"Checkpoint loaded from epoch {self.current_epoch}")
    
    def train(self, num_epochs: int, save_freq: int = 10):
        """The entire training process"""
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        start_time = time.time()
        
        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate_epoch()
            
            # Update scheduler
            if self.scheduler is not None:
                self.scheduler.step()
            
            # Log metrics
            self._log_epoch_metrics(train_metrics, val_metrics)
            
            # Save model
            is_best = val_metrics['loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics['loss']
            
            if epoch % save_freq == 0 or is_best:
                self.save_checkpoint(epoch, is_best)
            
            # Print epoch summary
            print(f"Epoch {epoch+1}/{num_epochs}:")
            print(f"  Train Loss: {train_metrics['loss']:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f}")
            print(f"  Best Val Loss: {self.best_val_loss:.4f}")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            print("-" * 50)
        
        total_time = time.time() - start_time
        print(f"Training completed in {total_time/3600:.2f} hours")
        
        # Save the final model
        self.save_checkpoint(num_epochs-1, False)
        
        # Close TensorBoard writer
        self.writer.close()
    
    def _log_epoch_metrics(self, train_metrics: Dict[str, float], val_metrics: Dict[str, float]):
        """Log epoch metrics to TensorBoard"""
        self.writer.add_scalar('Epoch/Train_Loss', train_metrics['loss'], self.current_epoch)
        self.writer.add_scalar('Epoch/Val_Loss', val_metrics['loss'], self.current_epoch)
        self.writer.add_scalar('Epoch/LR', self.optimizer.param_groups[0]['lr'], self.current_epoch)

class SegmentationTrainer(BaseTrainer):
    """Trainer for segmentation models"""
    
    def __init__(self, *args, num_classes: int = 2, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_classes = num_classes
        self.seg_metrics = SegmentationMetrics(num_classes=num_classes)
        
        # Extend metric trackers
        self.train_metrics = MetricTracker(['loss', 'iou', 'mean_iou', 'pixel_accuracy'])
        self.val_metrics = MetricTracker(['loss', 'iou', 'mean_iou', 'pixel_accuracy'])
    
    def train_epoch(self) -> Dict[str, float]:
        """Segmentation model training epoch"""
        self.model.train()
        self.train_metrics.reset()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1} [Train]")
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            
            loss.backward()
            self.optimizer.step()
            
            # Calculate metrics
            with torch.no_grad():
                metrics = self.seg_metrics.compute_all_metrics(outputs, targets)
                self.train_metrics.update(
                    loss=loss.item(),
                    iou=metrics['mean_iou'].item(),
                    mean_iou=metrics['mean_iou'].item(),
                    pixel_accuracy=metrics['pixel_accuracy'].item()
                )
            
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'mIoU': f'{metrics["mean_iou"]:.4f}',
                'Acc': f'{metrics["pixel_accuracy"]:.4f}'
            })
        
        return self.train_metrics.compute_average()
    
    def validate_epoch(self) -> Dict[str, float]:
        """Segmentation model validation epoch"""
        self.model.eval()
        self.val_metrics.reset()
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch+1} [Val]")
            
            for batch_idx, (inputs, targets) in enumerate(pbar):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                # Calculate metrics
                metrics = self.seg_metrics.compute_all_metrics(outputs, targets)
                self.val_metrics.update(
                    loss=loss.item(),
                    iou=metrics['mean_iou'].item(),
                    mean_iou=metrics['mean_iou'].item(),
                    pixel_accuracy=metrics['pixel_accuracy'].item()
                )
                
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'mIoU': f'{metrics["mean_iou"]:.4f}',
                    'Acc': f'{metrics["pixel_accuracy"]:.4f}'
                })
        
        return self.val_metrics.compute_average()

class ChangeDetectionTrainer(BaseTrainer):
    """Trainer for change detection models"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cls_metrics = ClassificationMetrics(num_classes=2)
        
        # Extend metric trackers
        self.train_metrics = MetricTracker(['loss', 'accuracy', 'precision', 'recall', 'f1_score'])
        self.val_metrics = MetricTracker(['loss', 'accuracy', 'precision', 'recall', 'f1_score'])
    
    def train_epoch(self) -> Dict[str, float]:
        """Change detection model training epoch"""
        self.model.train()
        self.train_metrics.reset()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1} [Train]")
        
        for batch_idx, (img1, img2, targets) in enumerate(pbar):
            img1, img2, targets = img1.to(self.device), img2.to(self.device), targets.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(img1, img2)
            loss = self.criterion(outputs, targets)
            
            loss.backward()
            self.optimizer.step()
            
            # Calculate metrics
            with torch.no_grad():
                metrics = self.cls_metrics.compute_all_metrics(outputs, targets)
                self.train_metrics.update(
                    loss=loss.item(),
                    accuracy=metrics['accuracy'],
                    precision=metrics['precision'],
                    recall=metrics['recall'],
                    f1_score=metrics['f1_score']
                )
            
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{metrics["accuracy"]:.4f}',
                'F1': f'{metrics["f1_score"]:.4f}'
            })
        
        return self.train_metrics.compute_average()
    
    def validate_epoch(self) -> Dict[str, float]:
        """Change detection model validation epoch"""
        self.model.eval()
        self.val_metrics.reset()
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch+1} [Val]")
            
            for batch_idx, (img1, img2, targets) in enumerate(pbar):
                img1, img2, targets = img1.to(self.device), img2.to(self.device), targets.to(self.device)
                
                outputs = self.model(img1, img2)
                loss = self.criterion(outputs, targets)
                
                # Calculate metrics
                metrics = self.cls_metrics.compute_all_metrics(outputs, targets)
                self.val_metrics.update(
                    loss=loss.item(),
                    accuracy=metrics['accuracy'],
                    precision=metrics['precision'],
                    recall=metrics['recall'],
                    f1_score=metrics['f1_score']
                )
                
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{metrics["accuracy"]:.4f}',
                    'F1': f'{metrics["f1_score"]:.4f}'
                })
        
        return self.val_metrics.compute_average()

class RegressionTrainer(BaseTrainer):
    """Trainer for regression models (health estimation)"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reg_metrics = RegressionMetrics()
        
        # Extend metric trackers
        self.train_metrics = MetricTracker(['loss', 'mse', 'mae', 'rmse', 'r2_score'])
        self.val_metrics = MetricTracker(['loss', 'mse', 'mae', 'rmse', 'r2_score'])
    
    def train_epoch(self) -> Dict[str, float]:
        """Regression model training epoch"""
        self.model.train()
        self.train_metrics.reset()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1} [Train]")
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            
            loss.backward()
            self.optimizer.step()
            
            # Calculate metrics
            with torch.no_grad():
                metrics = self.reg_metrics.compute_all_metrics(outputs, targets)
                self.train_metrics.update(
                    loss=loss.item(),
                    mse=metrics['mse'].item(),
                    mae=metrics['mae'].item(),
                    rmse=metrics['rmse'].item(),
                    r2_score=metrics['r2_score'].item()
                )
            
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'MSE': f'{metrics["mse"]:.4f}',
                'R²': f'{metrics["r2_score"]:.4f}'
            })
        
        return self.train_metrics.compute_average()
    
    def validate_epoch(self) -> Dict[str, float]:
        """Regression model validation epoch"""
        self.model.eval()
        self.val_metrics.reset()
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch+1} [Val]")
            
            for batch_idx, (inputs, targets) in enumerate(pbar):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                # Calculate metrics
                metrics = self.reg_metrics.compute_all_metrics(outputs, targets)
                self.val_metrics.update(
                    loss=loss.item(),
                    mse=metrics['mse'].item(),
                    mae=metrics['mae'].item(),
                    rmse=metrics['rmse'].item(),
                    r2_score=metrics['r2_score'].item()
                )
                
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'MSE': f'{metrics["mse"]:.4f}',
                    'R²': f'{metrics["r2_score"]:.4f}'
                })
        
        return self.val_metrics.compute_average()

def create_trainer(model_type: str, *args, **kwargs) -> BaseTrainer:
    """
    Create a trainer based on the model type.
    
    Args:
        model_type: The model type ('segmentation', 'change_detection', 'regression').
        *args, **kwargs: Parameters for creating the trainer.
        
    Returns:
        The corresponding trainer instance.
    """
    trainers = {
        'segmentation': SegmentationTrainer,
        'change_detection': ChangeDetectionTrainer,
        'regression': RegressionTrainer
    }
    
    if model_type not in trainers:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return trainers[model_type](*args, **kwargs)



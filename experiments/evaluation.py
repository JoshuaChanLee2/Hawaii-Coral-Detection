# experiments/evaluation.py
"""
Model evaluation utilities for coral reef ecosystem management system
Comprehensive model performance assessment
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
import logging
from pathlib import Path
import json
from sklearn.metrics import confusion_matrix, classification_report
import cv2

from utils.metrics import SegmentationMetrics, ClassificationMetrics, RegressionMetrics
from visualization.visualizer import CoralVisualizer

logger = logging.getLogger(__name__)

class ModelEvaluator:
    """
    Model evaluator for coral reef ecosystem management system
    
    This class provides comprehensive evaluation capabilities for
    coral reef monitoring models including segmentation, classification,
    and regression tasks.
    """
    
    def __init__(self, model: nn.Module, device: torch.device, task_type: str = 'segmentation'):
        """
        Initialize the model evaluator
        
        Args:
            model: Trained model to evaluate
            device: Device to run evaluation on
            task_type: Type of task (segmentation, classification, regression)
        """
        self.model = model
        self.device = device
        self.task_type = task_type
        self.model.eval()
        
        # Initialize metrics
        if task_type == 'segmentation':
            self.metrics = SegmentationMetrics(num_classes=2)
        elif task_type == 'classification':
            self.metrics = ClassificationMetrics(num_classes=2)
        elif task_type == 'regression':
            self.metrics = RegressionMetrics()
        else:
            raise ValueError(f"Unknown task type: {task_type}")
        
        # Initialize visualizer
        self.visualizer = CoralVisualizer()
        
        logger.info(f"Model evaluator initialized for {task_type} task")
    
    def evaluate_model(self, 
                      data_loader: DataLoader,
                      save_predictions: bool = True,
                      save_visualizations: bool = True,
                      output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Evaluate model on a dataset
        
        Args:
            data_loader: DataLoader for evaluation
            save_predictions: Whether to save predictions
            save_visualizations: Whether to save visualizations
            output_dir: Directory to save outputs
            
        Returns:
            Evaluation results dictionary
        """
        logger.info("Starting model evaluation...")
        
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
        
        all_predictions = []
        all_targets = []
        all_images = []
        all_metrics = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                # Move data to device
                images = batch['image'].to(self.device)
                targets = batch.get('mask', batch.get('class_id', batch.get('health_score')))
                
                if targets is not None:
                    targets = targets.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                
                # Process outputs based on task type
                if self.task_type == 'segmentation':
                    predictions = torch.sigmoid(outputs)
                    predictions = (predictions > 0.5).float()
                elif self.task_type == 'classification':
                    predictions = torch.softmax(outputs, dim=1)
                    predictions = torch.argmax(predictions, dim=1)
                elif self.task_type == 'regression':
                    predictions = outputs.squeeze()
                
                # Calculate metrics
                if targets is not None:
                    batch_metrics = self._calculate_batch_metrics(predictions, targets)
                    all_metrics.append(batch_metrics)
                
                # Store results
                all_predictions.append(predictions.cpu().numpy())
                all_targets.append(targets.cpu().numpy() if targets is not None else None)
                all_images.append(images.cpu().numpy())
                
                # Save predictions and visualizations
                if save_predictions or save_visualizations:
                    self._save_batch_results(
                        batch_idx, images, targets, predictions, 
                        save_predictions, save_visualizations, output_dir
                    )
        
        # Aggregate results
        results = self._aggregate_results(all_predictions, all_targets, all_metrics)
        
        # Save evaluation summary
        if output_dir:
            summary_path = Path(output_dir) / "evaluation_summary.json"
            with open(summary_path, 'w') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info("Model evaluation completed!")
        return results
    
    def _calculate_batch_metrics(self, predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        """Calculate metrics for a batch"""
        
        if self.task_type == 'segmentation':
            return self.metrics.calculate_metrics(predictions, targets)
        elif self.task_type == 'classification':
            return self.metrics.calculate_metrics(predictions, targets)
        elif self.task_type == 'regression':
            return self.metrics.calculate_metrics(predictions, targets)
        else:
            return {}
    
    def _save_batch_results(self, 
                           batch_idx: int,
                           images: torch.Tensor,
                           targets: Optional[torch.Tensor],
                           predictions: torch.Tensor,
                           save_predictions: bool,
                           save_visualizations: bool,
                           output_dir: Optional[str]):
        """Save batch results"""
        
        if not output_dir:
            return
        
        output_path = Path(output_dir)
        
        # Save predictions
        if save_predictions:
            pred_dir = output_path / "predictions"
            pred_dir.mkdir(exist_ok=True)
            
            for i in range(images.shape[0]):
                pred_data = {
                    'batch_idx': batch_idx,
                    'sample_idx': i,
                    'prediction': predictions[i].cpu().numpy().tolist(),
                    'target': targets[i].cpu().numpy().tolist() if targets is not None else None
                }
                
                pred_file = pred_dir / f"batch_{batch_idx}_sample_{i}.json"
                with open(pred_file, 'w') as f:
                    json.dump(pred_data, f, indent=2)
        
        # Save visualizations
        if save_visualizations:
            vis_dir = output_path / "visualizations"
            vis_dir.mkdir(exist_ok=True)
            
            for i in range(images.shape[0]):
                image = images[i].cpu().numpy()
                prediction = predictions[i].cpu().numpy()
                target = targets[i].cpu().numpy() if targets is not None else None
                
                # Create visualization
                if self.task_type == 'segmentation':
                    vis_image = self.visualizer.visualize_segmentation_results(
                        image, prediction, target
                    )
                elif self.task_type == 'classification':
                    vis_image = self.visualizer.visualize_classification_results(
                        image, prediction, target
                    )
                elif self.task_type == 'regression':
                    vis_image = self.visualizer.visualize_regression_results(
                        image, prediction, target
                    )
                
                # Save visualization
                vis_file = vis_dir / f"batch_{batch_idx}_sample_{i}.png"
                cv2.imwrite(str(vis_file), vis_image)
    
    def _aggregate_results(self, 
                          predictions: List[np.ndarray],
                          targets: List[Optional[np.ndarray]],
                          metrics: List[Dict[str, float]]) -> Dict[str, Any]:
        """Aggregate evaluation results"""
        
        # Concatenate all predictions and targets
        all_predictions = np.concatenate(predictions, axis=0)
        all_targets = np.concatenate([t for t in targets if t is not None], axis=0)
        
        # Calculate overall metrics
        overall_metrics = {}
        if metrics:
            for metric_name in metrics[0].keys():
                values = [m[metric_name] for m in metrics]
                overall_metrics[metric_name] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values)
                }
        
        # Create confusion matrix for classification
        confusion_mat = None
        if self.task_type == 'classification':
            confusion_mat = confusion_matrix(
                all_targets.flatten(), 
                all_predictions.flatten()
            )
        
        results = {
            'overall_metrics': overall_metrics,
            'confusion_matrix': confusion_mat.tolist() if confusion_mat is not None else None,
            'num_samples': len(all_predictions),
            'task_type': self.task_type
        }
        
        return results
    
    def compare_models(self, 
                      model_results: Dict[str, Dict[str, Any]],
                      output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Compare multiple models
        
        Args:
            model_results: Dictionary mapping model names to results
            output_dir: Directory to save comparison results
            
        Returns:
            Comparison results
        """
        logger.info("Comparing models...")
        
        comparison_results = {}
        
        # Compare metrics
        for metric_name in list(model_results.values())[0]['overall_metrics'].keys():
            metric_comparison = {}
            for model_name, results in model_results.items():
                metric_comparison[model_name] = results['overall_metrics'][metric_name]['mean']
            
            comparison_results[metric_name] = metric_comparison
        
        # Create comparison plots
        if output_dir:
            self._create_comparison_plots(model_results, comparison_results, output_dir)
        
        logger.info("Model comparison completed!")
        return comparison_results
    
    def _create_comparison_plots(self, 
                                model_results: Dict[str, Dict[str, Any]],
                                comparison_results: Dict[str, Dict[str, Any]],
                                output_dir: str):
        """Create comparison plots"""
        
        output_path = Path(output_dir)
        plots_dir = output_path / "comparison_plots"
        plots_dir.mkdir(exist_ok=True)
        
        # Create metric comparison plot
        plt.figure(figsize=(12, 8))
        
        metrics = list(comparison_results.keys())
        models = list(comparison_results[metrics[0]].keys())
        
        x = np.arange(len(metrics))
        width = 0.35
        
        for i, model in enumerate(models):
            values = [comparison_results[metric][model] for metric in metrics]
            plt.bar(x + i * width, values, width, label=model)
        
        plt.xlabel('Metrics')
        plt.ylabel('Score')
        plt.title('Model Comparison')
        plt.xticks(x + width / 2, metrics, rotation=45)
        plt.legend()
        plt.tight_layout()
        
        plot_path = plots_dir / "metric_comparison.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create confusion matrix comparison
        if self.task_type == 'classification':
            fig, axes = plt.subplots(1, len(model_results), figsize=(5 * len(model_results), 4))
            if len(model_results) == 1:
                axes = [axes]
            
            for i, (model_name, results) in enumerate(model_results.items()):
                if results['confusion_matrix'] is not None:
                    sns.heatmap(results['confusion_matrix'], annot=True, fmt='d', ax=axes[i])
                    axes[i].set_title(f'{model_name} Confusion Matrix')
            
            plt.tight_layout()
            plot_path = plots_dir / "confusion_matrix_comparison.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()

def evaluate_model(model: nn.Module,
                  data_loader: DataLoader,
                  device: torch.device,
                  task_type: str = 'segmentation',
                  output_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Convenience function to evaluate a model
    
    Args:
        model: Trained model to evaluate
        data_loader: DataLoader for evaluation
        device: Device to run evaluation on
        task_type: Type of task
        output_dir: Directory to save outputs
        
    Returns:
        Evaluation results
    """
    evaluator = ModelEvaluator(model, device, task_type)
    return evaluator.evaluate_model(data_loader, output_dir=output_dir)

# utils/metrics.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, r2_score
from typing import Dict, List, Tuple, Optional

class SegmentationMetrics:
    """Evaluation metrics class for segmentation models"""
    
    def __init__(self, num_classes: int = 2, ignore_index: int = -1):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
    
    def iou(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Calculate IoU (Intersection over Union)
        
        Args:
            pred: Prediction values (B, C, H, W) or (B, H, W)
            target: Ground truth values (B, H, W)
            
        Returns:
            IoU value (C,) or scalar
        """
        if pred.dim() == 4:
            pred = torch.argmax(pred, dim=1)
        
        # Calculate IoU for each class
        ious = []
        for cls in range(self.num_classes):
            pred_cls = (pred == cls)
            target_cls = (target == cls)
            
            intersection = (pred_cls & target_cls).float().sum()
            union = (pred_cls | target_cls).float().sum()
            
            if union == 0:
                iou = torch.tensor(1.0 if intersection == 0 else 0.0)
            else:
                iou = intersection / union
            
            ious.append(iou)
        
        return torch.stack(ious)
    
    def mean_iou(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate Mean IoU"""
        ious = self.iou(pred, target)
        return ious.mean()
    
    def pixel_accuracy(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate pixel accuracy"""
        if pred.dim() == 4:
            pred = torch.argmax(pred, dim=1)
        
        correct = (pred == target).float().sum()
        total = target.numel()
        
        return correct / total
    
    def dice_coefficient(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate Dice coefficient"""
        if pred.dim() == 4:
            pred = torch.argmax(pred, dim=1)
        
        # Dice coefficient for each class
        dices = []
        for cls in range(self.num_classes):
            pred_cls = (pred == cls).float()
            target_cls = (target == cls).float()
            
            intersection = (pred_cls * target_cls).sum()
            dice = (2.0 * intersection) / (pred_cls.sum() + target_cls.sum() + 1e-8)
            dices.append(dice)
        
        return torch.stack(dices)
    
    def compute_all_metrics(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Calculate all segmentation metrics"""
        return {
            'iou': self.iou(pred, target),
            'mean_iou': self.mean_iou(pred, target),
            'pixel_accuracy': self.pixel_accuracy(pred, target),
            'dice': self.dice_coefficient(pred, target)
        }

class ClassificationMetrics:
    """Evaluation metrics class for classification models"""
    
    def __init__(self, num_classes: int = 2):
        self.num_classes = num_classes
    
    def precision_recall_f1(self, pred: torch.Tensor, target: torch.Tensor, 
                           average: str = 'macro') -> Dict[str, float]:
        """
        Calculate Precision, Recall, F1-Score
        
        Args:
            pred: Prediction values (B, C) or (B,)
            target: Ground truth values (B,)
            average: Averaging method ('macro', 'micro', 'weighted')
        """
        if pred.dim() == 2:
            pred = torch.argmax(pred, dim=1)
        
        # Move to CPU and convert to numpy
        pred_np = pred.cpu().numpy()
        target_np = target.cpu().numpy()
        
        precision = precision_score(target_np, pred_np, average=average)
        recall = recall_score(target_np, pred_np, average=average)
        f1 = f1_score(target_np, pred_np, average=average)
        
        return {'precision': float(precision), 'recall': float(recall), 'f1_score': float(f1)}
    
    def accuracy(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate accuracy"""
        if pred.dim() == 2:
            pred = torch.argmax(pred, dim=1)
        
        correct = (pred == target).float().sum()
        total = target.numel()
        
        return correct / total
    
    def confusion_matrix(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate confusion matrix"""
        if pred.dim() == 2:
            pred = torch.argmax(pred, dim=1)
        
        # Create confusion matrix
        cm = torch.zeros(self.num_classes, self.num_classes, dtype=torch.long)
        
        for i in range(self.num_classes):
            for j in range(self.num_classes):
                cm[i, j] = ((pred == i) & (target == j)).sum()
        
        return cm
    
    def compute_all_metrics(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
        """Calculate all classification metrics"""
        metrics = self.precision_recall_f1(pred, target)
        metrics['accuracy'] = self.accuracy(pred, target).item()
        
        return metrics

class RegressionMetrics:
    """Evaluation metrics class for regression models (health estimation)"""
    
    def __init__(self):
        pass
    
    def mse(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate Mean Squared Error"""
        return F.mse_loss(pred, target)
    
    def mae(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate Mean Absolute Error"""
        return F.l1_loss(pred, target)
    
    def rmse(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate Root Mean Squared Error"""
        return torch.sqrt(self.mse(pred, target))
    
    def r2_score(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate R² Score"""
        # Move to CPU and convert to numpy
        pred_np = pred.detach().cpu().numpy()
        target_np = target.detach().cpu().numpy()
        
        r2 = r2_score(target_np, pred_np)
        return torch.tensor(r2)
    
    def mape(self, pred: torch.Tensor, target: torch.Tensor, epsilon: float = 1e-8) -> torch.Tensor:
        """Calculate Mean Absolute Percentage Error"""
        return torch.mean(torch.abs((target - pred) / (target + epsilon))) * 100
    
    def compute_all_metrics(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Calculate all regression metrics"""
        return {
            'mse': self.mse(pred, target),
            'mae': self.mae(pred, target),
            'rmse': self.rmse(pred, target),
            'r2_score': self.r2_score(pred, target),
            'mape': self.mape(pred, target)
        }

class ChangeDetectionMetrics:
    """Evaluation metrics class for change detection models"""
    
    def __init__(self):
        self.classification_metrics = ClassificationMetrics(num_classes=2)
    
    def change_detection_accuracy(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
        """Calculate change detection accuracy"""
        return self.classification_metrics.compute_all_metrics(pred, target)
    
    def false_positive_rate(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate False Positive Rate"""
        if pred.dim() == 2:
            pred = torch.argmax(pred, dim=1)
        
        # Predicted change but no actual change
        fp = ((pred == 1) & (target == 0)).float().sum()
        # Actually no change
        tn = (target == 0).float().sum()
        
        if tn == 0:
            return torch.tensor(0.0)
        
        return fp / tn
    
    def false_negative_rate(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calculate False Negative Rate"""
        if pred.dim() == 2:
            pred = torch.argmax(pred, dim=1)
        
        # Predicted no change but actual change
        fn = ((pred == 0) & (target == 1)).float().sum()
        # Actually change
        tp = (target == 1).float().sum()
        
        if tp == 0:
            return torch.tensor(0.0)
        
        return fn / tp

class MetricTracker:
    """Class for tracking and averaging evaluation metrics"""
    
    def __init__(self, metrics: List[str]):
        self.metrics = metrics
        self.reset()
    
    def reset(self):
        """Reset metrics"""
        self.values = {metric: [] for metric in self.metrics}
    
    def update(self, **kwargs):
        """Update metrics"""
        for metric, value in kwargs.items():
            if metric in self.values:
                if isinstance(value, torch.Tensor):
                    value = value.item()
                self.values[metric].append(value)
    
    def compute_average(self) -> Dict[str, float]:
        """Calculate average metrics"""
        averages = {}
        for metric, values in self.values.items():
            if values:
                averages[metric] = np.mean(values)
            else:
                averages[metric] = 0.0
        return averages
    
    def get_summary(self) -> str:
        """Return summary string of metrics"""
        averages = self.compute_average()
        summary = "Metrics Summary:"
        for metric, value in averages.items():
            summary += f"  {metric}: {value:.4f}"
        return summary

def test_metrics():
    """Test evaluation metrics"""
    print("=== Segmentation Metrics Test ===")
    
    # Test segmentation metrics
    seg_metrics = SegmentationMetrics(num_classes=2)
    pred_seg = torch.randn(2, 2, 64, 64)
    target_seg = torch.randint(0, 2, (2, 64, 64))
    
    seg_results = seg_metrics.compute_all_metrics(pred_seg, target_seg)
    for metric, value in seg_results.items():
        print(f"{metric}: {value}")
    
    print("=== Classification Metrics Test ===")
    
    # Test classification metrics
    cls_metrics = ClassificationMetrics(num_classes=2)
    pred_cls = torch.randn(4, 2)
    target_cls = torch.randint(0, 2, (4,))
    
    cls_results = cls_metrics.compute_all_metrics(pred_cls, target_cls)
    for metric, value in cls_results.items():
        print(f"{metric}: {value:.4f}")
    
    print("=== Regression Metrics Test ===")
    
    # Test regression metrics
    reg_metrics = RegressionMetrics()
    pred_reg = torch.rand(4, 1)
    target_reg = torch.rand(4, 1)
    
    reg_results = reg_metrics.compute_all_metrics(pred_reg, target_reg)
    for metric, value in reg_results.items():
        print(f"{metric}: {value:.4f}")
    
    print("=== Metric Tracker Test ===")
    
    # Test metric tracker
    tracker = MetricTracker(['accuracy', 'loss'])
    for i in range(5):
        tracker.update(accuracy=0.8 + i*0.02, loss=0.5 - i*0.05)
    
    print(tracker.get_summary())

if __name__ == "__main__":
    test_metrics()

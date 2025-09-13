# utils/losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List

class DiceLoss(nn.Module):
    """Dice Loss for segmentation"""
    
    def __init__(self, smooth: float = 1e-8):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Prediction value (B, C, H, W)
            target: Ground truth value (B, H, W) - class index
        """
        # Apply Softmax
        pred = F.softmax(pred, dim=1)
        
        # One-hot encoding
        target_one_hot = F.one_hot(target, num_classes=pred.shape[1]).permute(0, 3, 1, 2).float()
        
        # Calculate Dice coefficient
        intersection = (pred * target_one_hot).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        return 1.0 - dice.mean()

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Prediction value (B, C, H, W)
            target: Ground truth value (B, H, W) - class index
        """
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class CombinedLoss(nn.Module):
    """Combined Loss (Cross Entropy + Dice Loss)"""
    
    def __init__(self, ce_weight: float = 0.5, dice_weight: float = 0.5):
        super(CombinedLoss, self).__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce_loss = nn.CrossEntropyLoss()
        self.dice_loss = DiceLoss()
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = self.ce_loss(pred, target)
        dice = self.dice_loss(pred, target)
        
        return self.ce_weight * ce + self.dice_weight * dice

class HealthEstimationLoss(nn.Module):
    """Loss function for health estimation"""
    
    def __init__(self, mse_weight: float = 0.5, mae_weight: float = 0.5):
        super(HealthEstimationLoss, self).__init__()
        self.mse_weight = mse_weight
        self.mae_weight = mae_weight
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predicted health score (B, 1) - 0~1 range
            target: Actual health score (B, 1) - 0~1 range
        """
        mse_loss = F.mse_loss(pred, target)
        mae_loss = F.l1_loss(pred, target)
        
        return self.mse_weight * mse_loss + self.mae_weight * mae_loss

class ChangeDetectionLoss(nn.Module):
    """Loss function for change detection"""
    
    def __init__(self, focal_alpha: float = 1.0, focal_gamma: float = 2.0):
        super(ChangeDetectionLoss, self).__init__()
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Prediction value (B, 2) - [no_change, change]
            target: Ground truth value (B,) - 0: no_change, 1: change
        """
        return self.focal_loss(pred, target)

class DeepSupervisionLoss(nn.Module):
    """Loss function for Deep Supervision in UNet++"""
    
    def __init__(self, weights: Optional[List[float]] = None):
        super(DeepSupervisionLoss, self).__init__()
        if weights is None:
            weights = [0.5, 0.3, 0.15, 0.05]  # Weights according to depth
        self.weights = weights
        self.base_loss = CombinedLoss()
    
    def forward(self, preds: List[torch.Tensor], target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            preds: List of multi-scale prediction values
            target: Ground truth value (B, H, W)
        """
        total_loss = 0.0
        
        for i, pred in enumerate(preds):
            weight = self.weights[i] if i < len(self.weights) else 0.0
            loss = self.base_loss(pred, target)
            total_loss += weight * loss
        
        return total_loss

def get_loss_function(loss_type: str, **kwargs) -> nn.Module:
    """
    Loss function factory function
    
    Args:
        loss_type: Loss function type
        **kwargs: Parameters for each loss function
        
    Returns:
        Loss function instance
    """
    loss_functions = {
        'cross_entropy': nn.CrossEntropyLoss,
        'dice': DiceLoss,
        'focal': FocalLoss,
        'combined': CombinedLoss,
        'health_estimation': HealthEstimationLoss,
        'change_detection': ChangeDetectionLoss,
        'deep_supervision': DeepSupervisionLoss
    }
    
    if loss_type not in loss_functions:
        raise ValueError(f"Unknown loss type: {loss_type}")
    
    return loss_functions[loss_type](**kwargs)

def test_losses():
    """Test loss functions"""
    print("=== Loss Functions Test ===")
    
    # Segmentation loss test
    pred_seg = torch.randn(2, 2, 64, 64)
    target_seg = torch.randint(0, 2, (2, 64, 64))
    
    # Cross Entropy Loss
    ce_loss = nn.CrossEntropyLoss()
    ce_value = ce_loss(pred_seg, target_seg)
    print(f"Cross Entropy Loss: {ce_value:.4f}")
    
    # Dice Loss
    dice_loss = DiceLoss()
    dice_value = dice_loss(pred_seg, target_seg)
    print(f"Dice Loss: {dice_value:.4f}")
    
    # Combined Loss
    combined_loss = CombinedLoss()
    combined_value = combined_loss(pred_seg, target_seg)
    print(f"Combined Loss: {combined_value:.4f}")
    
    # Regression loss test
    pred_reg = torch.rand(4, 1)
    target_reg = torch.rand(4, 1)
    
    health_loss = HealthEstimationLoss()
    health_value = health_loss(pred_reg, target_reg)
    print(f"Health Estimation Loss: {health_value:.4f}")
    
    # Change detection loss test
    pred_change = torch.randn(4, 2)
    target_change = torch.randint(0, 2, (4,))
    
    change_loss = ChangeDetectionLoss()
    change_value = change_loss(pred_change, target_change)
    print(f"Change Detection Loss: {change_value:.4f}")

if __name__ == "__main__":
    test_losses()

# utils/optimizers.py
import torch
import torch.optim as optim
from typing import Dict, Any, Optional

def create_optimizer(model: torch.nn.Module, 
                    optimizer_type: str = 'adam',
                    learning_rate: float = 1e-4,
                    weight_decay: float = 1e-5,
                    **kwargs) -> optim.Optimizer:
    """
    Create an optimizer.
    
    Args:
        model: The model.
        optimizer_type: The type of optimizer.
        learning_rate: The learning rate.
        weight_decay: The weight decay.
        **kwargs: Additional parameters.
        
    Returns:
        An optimizer instance.
    """
    optimizer_type = optimizer_type.lower()
    
    if optimizer_type == 'adam':
        return optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=kwargs.get('betas', (0.9, 0.999)),
            eps=kwargs.get('eps', 1e-8)
        )
    
    elif optimizer_type == 'adamw':
        return optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=kwargs.get('betas', (0.9, 0.999)),
            eps=kwargs.get('eps', 1e-8)
        )
    
    elif optimizer_type == 'sgd':
        return optim.SGD(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            momentum=kwargs.get('momentum', 0.9),
            nesterov=kwargs.get('nesterov', True)
        )
    
    elif optimizer_type == 'rmsprop':
        return optim.RMSprop(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            alpha=kwargs.get('alpha', 0.99),
            eps=kwargs.get('eps', 1e-8)
        )
    
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")

def create_scheduler(optimizer: optim.Optimizer,
                    scheduler_type: str = 'step',
                    **kwargs) -> Optional[optim.lr_scheduler._LRScheduler]:
    """
    Create a learning rate scheduler.
    
    Args:
        optimizer: The optimizer.
        scheduler_type: The type of scheduler.
        **kwargs: Additional parameters.
        
    Returns:
        A scheduler instance or None.
    """
    scheduler_type = scheduler_type.lower()
    
    if scheduler_type == 'step':
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=kwargs.get('step_size', 30),
            gamma=kwargs.get('gamma', 0.1)
        )
    
    elif scheduler_type == 'multistep':
        return optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=kwargs.get('milestones', [30, 60, 90]),
            gamma=kwargs.get('gamma', 0.1)
        )
    
    elif scheduler_type == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=kwargs.get('T_max', 100),
            eta_min=kwargs.get('eta_min', 0)
        )
    
    elif scheduler_type == 'plateau':
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=kwargs.get('mode', 'min'),
            factor=kwargs.get('factor', 0.5),
            patience=kwargs.get('patience', 10),
            verbose=kwargs.get('verbose', True)
        )

    elif scheduler_type == 'exponential':
        return optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=kwargs.get('gamma', 0.95)
        )  # type: ignore

    elif scheduler_type == 'none' or scheduler_type is None:
        return None

    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")

def get_optimizer_config(model_type: str) -> Dict[str, Any]:
    """
    Return the default optimizer configuration for a given model type.
    
    Args:
        model_type: The model type.
        
    Returns:
        A dictionary of optimizer settings.
    """
    configs = {
        'unet': {
            'optimizer_type': 'adam',
            'learning_rate': 1e-4,
            'weight_decay': 1e-5,
            'scheduler_type': 'step',
            'step_size': 30,
            'gamma': 0.1
        },
        'unet_plus_plus': {
            'optimizer_type': 'adam',
            'learning_rate': 1e-4,
            'weight_decay': 1e-5,
            'scheduler_type': 'cosine',
            'T_max': 100
        },
        'siamese_cnn': {
            'optimizer_type': 'adamw',
            'learning_rate': 1e-4,
            'weight_decay': 1e-4,
            'scheduler_type': 'plateau',
            'patience': 5
        },
        'cnn_regression': {
            'optimizer_type': 'adam',
            'learning_rate': 1e-3,
            'weight_decay': 1e-5,
            'scheduler_type': 'step',
            'step_size': 20,
            'gamma': 0.5
        }
    }
    
    return configs.get(model_type, configs['unet'])

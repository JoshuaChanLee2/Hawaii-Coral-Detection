# visualization/plot_utils.py
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import torch
from pathlib import Path

def plot_training_curves(train_losses: List[float],
                        val_losses: List[float],
                        train_metrics: Optional[Dict[str, List[float]]] = None,
                        val_metrics: Optional[Dict[str, List[float]]] = None,
                        save_path: Optional[str] = None,
                        title: str = 'Training Progress') -> None:
    """
    Visualize training curves.
    
    Args:
        train_losses: List of training losses.
        val_losses: List of validation losses.
        train_metrics: Dictionary of training metrics.
        val_metrics: Dictionary of validation metrics.
        save_path: Path to save the plot.
        title: Title of the plot.
    """
    epochs = range(1, len(train_losses) + 1)
    
    # Determine the number of subplots
    n_plots = 1
    if train_metrics is not None:
        n_plots += len(train_metrics)
    
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]
    
    # Loss curve
    axes[0].plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Metric curves
    if train_metrics is not None:
        for i, (metric_name, train_values) in enumerate(train_metrics.items(), 1):
            if i < len(axes):
                axes[i].plot(epochs, train_values, 'b-', label=f'Train {metric_name}', linewidth=2)
                
                if val_metrics is not None and metric_name in val_metrics:
                    val_values = val_metrics[metric_name]
                    axes[i].plot(epochs, val_values, 'r-', label=f'Val {metric_name}', linewidth=2)
                
                axes[i].set_xlabel('Epoch')
                axes[i].set_ylabel(metric_name.replace('_', ' ').title())
                axes[i].set_title(f'Training and Validation {metric_name.replace("_", " ").title()}')
                axes[i].legend()
                axes[i].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def plot_confusion_matrix(y_true: np.ndarray,
                         y_pred: np.ndarray,
                         class_names: List[str] = None,
                         normalize: bool = False,
                         save_path: Optional[str] = None,
                         title: str = 'Confusion Matrix') -> None:
    """
    Visualize the confusion matrix.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        class_names: List of class names.
        normalize: Whether to normalize the matrix.
        save_path: Path to save the plot.
        title: Title of the plot.
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    
    plt.title(title)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def plot_metrics_comparison(metrics_dict: Dict[str, Dict[str, float]],
                           metrics_to_plot: List[str] = None,
                           save_path: Optional[str] = None,
                           title: str = 'Metrics Comparison') -> None:
    """
    Visualize a comparison of metrics.
    
    Args:
        metrics_dict: Dictionary of metrics for each model.
        metrics_to_plot: List of metrics to visualize.
        save_path: Path to save the plot.
        title: Title of the plot.
    """
    if metrics_to_plot is None:
        # Collect all metrics
        all_metrics = set()
        for model_metrics in metrics_dict.values():
            all_metrics.update(model_metrics.keys())
        metrics_to_plot = list(all_metrics)
    
    # Create a DataFrame
    df_data = []
    for model_name, metrics in metrics_dict.items():
        for metric in metrics_to_plot:
            if metric in metrics:
                df_data.append({
                    'Model': model_name,
                    'Metric': metric,
                    'Value': metrics[metric]
                })
    
    df = pd.DataFrame(df_data)
    
    if df.empty:
        print("No data to plot")
        return
    
    # Visualize
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    # 1. Bar chart
    pivot_df = df.pivot(index='Model', columns='Metric', values='Value')
    pivot_df.plot(kind='bar', ax=axes[0], width=0.8)
    axes[0].set_title('Metrics by Model')
    axes[0].set_xlabel('Model')
    axes[0].set_ylabel('Score')
    axes[0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[0].tick_params(axis='x', rotation=45)
    
    # 2. Heatmap
    sns.heatmap(pivot_df, annot=True, fmt='.3f', cmap='YlOrRd', ax=axes[1])
    axes[1].set_title('Metrics Heatmap')
    
    # 3. Box plot
    sns.boxplot(data=df, x='Metric', y='Value', ax=axes[2])
    axes[2].set_title('Metric Distribution')
    axes[2].tick_params(axis='x', rotation=45)
    
    # 4. Line plot
    for model in df['Model'].unique():
        model_data = df[df['Model'] == model]
        axes[3].plot(model_data['Metric'], model_data['Value'], 
                    marker='o', label=model, linewidth=2)
    axes[3].set_title('Metrics Trend')
    axes[3].set_xlabel('Metric')
    axes[3].set_ylabel('Score')
    axes[3].legend()
    axes[3].tick_params(axis='x', rotation=45)
    axes[3].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def plot_feature_importance(feature_names: List[str],
                           importance_scores: np.ndarray,
                           top_k: int = 10,
                           save_path: Optional[str] = None,
                           title: str = 'Feature Importance') -> None:
    """
    Visualize feature importance.
    
    Args:
        feature_names: List of feature names.
        importance_scores: Importance scores.
        top_k: Display only the top k features.
        save_path: Path to save the plot.
        title: Title of the plot.
    """
    # Select top k features
    top_indices = np.argsort(importance_scores)[-top_k:]
    top_features = [feature_names[i] for i in top_indices]
    top_scores = importance_scores[top_indices]
    
    plt.figure(figsize=(10, 6))
    bars = plt.barh(range(len(top_features)), top_scores, color='skyblue', alpha=0.7)
    
    plt.yticks(range(len(top_features)), top_features)
    plt.xlabel('Importance Score')
    plt.title(title)
    plt.grid(True, alpha=0.3, axis='x')
    
    # Display values
    for i, (bar, score) in enumerate(zip(bars, top_scores)):
        plt.text(score + 0.01, i, f'{score:.3f}', 
                va='center', ha='left', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def plot_learning_rate_schedule(epochs: int,
                               initial_lr: float,
                               scheduler_type: str = 'step',
                               scheduler_params: Dict = None,
                               save_path: Optional[str] = None,
                               title: str = 'Learning Rate Schedule') -> None:
    """
    Visualize the learning rate schedule.
    
    Args:
        epochs: Total number of epochs.
        initial_lr: Initial learning rate.
        scheduler_type: Type of scheduler.
        scheduler_params: Parameters for the scheduler.
        save_path: Path to save the plot.
        title: Title of the plot.
    """
    if scheduler_params is None:
        scheduler_params = {}
    
    # Create a dummy optimizer and scheduler
    import torch.optim as optim
    from utils.optimizers import create_scheduler
    
    dummy_model = torch.nn.Linear(1, 1)
    optimizer = optim.Adam(dummy_model.parameters(), lr=initial_lr)
    scheduler = create_scheduler(optimizer, scheduler_type, **scheduler_params)
    
    # Track learning rate
    lr_history = []
    for epoch in range(epochs):
        lr_history.append(optimizer.param_groups[0]['lr'])
        scheduler.step()
    
    # Visualize
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, epochs + 1), lr_history, 'b-', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def test_plot_utils():
    """Test plot utilities"""
    print("Testing plot utilities...")
    
    # Create dummy data
    epochs = 50
    train_losses = [1.0 * np.exp(-0.1 * i) + 0.1 + 0.05 * np.random.randn() for i in range(epochs)]
    val_losses = [0.8 * np.exp(-0.08 * i) + 0.15 + 0.03 * np.random.randn() for i in range(epochs)]
    
    train_metrics = {
        'accuracy': [0.5 + 0.4 * (1 - np.exp(-0.1 * i)) + 0.02 * np.random.randn() for i in range(epochs)],
        'f1_score': [0.4 + 0.35 * (1 - np.exp(-0.12 * i)) + 0.02 * np.random.randn() for i in range(epochs)]
    }
    
    val_metrics = {
        'accuracy': [0.45 + 0.35 * (1 - np.exp(-0.08 * i)) + 0.02 * np.random.randn() for i in range(epochs)],
        'f1_score': [0.35 + 0.3 * (1 - np.exp(-0.1 * i)) + 0.02 * np.random.randn() for i in range(epochs)]
    }
    
    # Test training curves plot
    plot_training_curves(train_losses, val_losses, train_metrics, val_metrics)
    
    # Test metrics comparison plot
    metrics_dict = {
        'Model A': {'accuracy': 0.85, 'precision': 0.82, 'recall': 0.88, 'f1_score': 0.85},
        'Model B': {'accuracy': 0.87, 'precision': 0.85, 'recall': 0.89, 'f1_score': 0.87},
        'Model C': {'accuracy': 0.83, 'precision': 0.80, 'recall': 0.86, 'f1_score': 0.83}
    }
    plot_metrics_comparison(metrics_dict)
    
    # Test learning rate schedule plot
    plot_learning_rate_schedule(100, 1e-4, 'step', {'step_size': 30, 'gamma': 0.1})
    
    print("Plot utilities tests completed!")

if __name__ == "__main__":
    test_plot_utils()

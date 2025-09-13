# visualization/visualizer.py
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union
import cv2
from pathlib import Path

class CoralVisualizer:
    """Visualization class for coral reef analysis results"""
    
    def __init__(self, 
                 figsize: Tuple[int, int] = (15, 10),
                 dpi: int = 100,
                 colormap: str = 'viridis',
                 save_dir: str = 'visualization_results'):
        self.figsize = figsize
        self.dpi = dpi
        self.colormap = colormap
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        # Set up custom colormaps for coral reefs
        self._setup_coral_colormaps()
        
        # Set font for Korean (Windows)
        plt.rcParams['font.family'] = 'DejaVu Sans'
        plt.rcParams['axes.unicode_minus'] = False
    
    def _setup_coral_colormaps(self):
        """Set up custom colormaps for coral reefs"""
        # Health colormap (red-yellow-green)
        colors_health = ['#FF0000', '#FFA500', '#FFFF00', '#90EE90', '#00FF00']
        self.health_cmap = LinearSegmentedColormap.from_list('coral_health', colors_health)
        
        # Risk colormap (blue-yellow-red)
        colors_risk = ['#0000FF', '#00FFFF', '#FFFF00', '#FFA500', '#FF0000']
        self.risk_cmap = LinearSegmentedColormap.from_list('coral_risk', colors_risk)
        
        # Change detection colormap (gray-yellow-red)
        colors_change = ['#808080', '#FFFF00', '#FFA500', '#FF0000']
        self.change_cmap = LinearSegmentedColormap.from_list('coral_change', colors_change)
    
    def visualize_segmentation_results(self, 
                                     images: torch.Tensor,
                                     predictions: torch.Tensor,
                                     targets: torch.Tensor,
                                     titles: List[str] = None,
                                     save_name: str = 'segmentation_results.png') -> None:
        """
        Visualize segmentation results.
        
        Args:
            images: Original images (B, C, H, W).
            predictions: Predicted masks (B, H, W) or (B, C, H, W).
            targets: Ground truth masks (B, H, W).
            titles: Titles for each image.
            save_name: Filename to save the plot.
        """
        batch_size = images.shape[0]
        
        if predictions.dim() == 4:
            predictions = torch.argmax(predictions, dim=1)
        
        fig, axes = plt.subplots(3, batch_size, figsize=(self.figsize[0], self.figsize[1]//2))
        if batch_size == 1:
            axes = axes.reshape(-1, 1)
        
        for i in range(batch_size):
            # Original image
            img = images[i].permute(1, 2, 0).cpu().numpy()
            if img.shape[2] == 3:
                img = (img - img.min()) / (img.max() - img.min())
            
            axes[0, i].imshow(img)
            axes[0, i].set_title(f'Original {titles[i] if titles else i+1}')
            axes[0, i].axis('off')
            
            # Predicted mask
            pred_mask = predictions[i].cpu().numpy()
            axes[1, i].imshow(pred_mask, cmap='tab10', alpha=0.7)
            axes[1, i].set_title(f'Prediction {titles[i] if titles else i+1}')
            axes[1, i].axis('off')
            
            # Ground truth mask
            target_mask = targets[i].cpu().numpy()
            axes[2, i].imshow(target_mask, cmap='tab10', alpha=0.7)
            axes[2, i].set_title(f'Ground Truth {titles[i] if titles else i+1}')
            axes[2, i].axis('off')
        
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=self.dpi, bbox_inches='tight')
        plt.show()
    
    def visualize_health_heatmap(self, 
                               health_scores: np.ndarray,
                               coordinates: Optional[np.ndarray] = None,
                               image: Optional[np.ndarray] = None,
                               title: str = 'Coral Health Heatmap',
                               save_name: str = 'health_heatmap.png') -> None:
        """
        Visualize a health heatmap.
        
        Args:
            health_scores: Health scores (H, W) or (N,) - range 0~1.
            coordinates: Coordinate information (N, 2) - if health_scores is 1D.
            image: Background image (H, W, C).
            title: Title of the plot.
            save_name: Filename to save the plot.
        """
        fig, ax = plt.subplots(1, 1, figsize=self.figsize)
        
        if health_scores.ndim == 1 and coordinates is not None:
            # Convert 1D scores to a 2D grid
            x_coords, y_coords = coordinates[:, 0], coordinates[:, 1]
            x_min, x_max = x_coords.min(), x_coords.max()
            y_min, y_max = y_coords.min(), y_coords.max()
            
            # Create grid
            grid_size = 50
            x_grid = np.linspace(x_min, x_max, grid_size)
            y_grid = np.linspace(y_min, y_max, grid_size)
            X, Y = np.meshgrid(x_grid, y_grid)
            
            # Create a 2D map through interpolation
            from scipy.interpolate import griddata
            Z = griddata(coordinates, health_scores, (X, Y), method='cubic', fill_value=0)
            
            im = ax.contourf(X, Y, Z, levels=20, cmap=self.health_cmap, alpha=0.8)
            
        else:
            # 2D health map
            im = ax.imshow(health_scores, cmap=self.health_cmap, alpha=0.8)
        
        # Composite with background image
        if image is not None:
            ax.imshow(image, alpha=0.3, extent=ax.get_xlim() + ax.get_ylim())
        
        # Set colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Health Score (0: Poor, 1: Excellent)', rotation=270, labelpad=20)
        
        # Add contour lines for different levels
        levels = [0.2, 0.4, 0.6, 0.8]
        if health_scores.ndim == 2:
            ax.contour(health_scores, levels=levels, colors='white', linewidths=1, alpha=0.7)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Longitude' if coordinates is not None else 'X Coordinate')
        ax.set_ylabel('Latitude' if coordinates is not None else 'Y Coordinate')
        
        # Add legend
        legend_elements = [
            patches.Patch(color='#FF0000', label='Critical (0.0-0.2)'),
            patches.Patch(color='#FFA500', label='Poor (0.2-0.4)'),
            patches.Patch(color='#FFFF00', label='Fair (0.4-0.6)'),
            patches.Patch(color='#90EE90', label='Good (0.6-0.8)'),
            patches.Patch(color='#00FF00', label='Excellent (0.8-1.0)')
        ]
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.3, 1))
        
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=self.dpi, bbox_inches='tight')
        plt.show()
    
    def visualize_risk_map(self, 
                          risk_scores: np.ndarray,
                          change_intensity: Optional[np.ndarray] = None,
                          health_scores: Optional[np.ndarray] = None,
                          coordinates: Optional[np.ndarray] = None,
                          image: Optional[np.ndarray] = None,
                          title: str = 'Coral Risk Assessment Map',
                          save_name: str = 'risk_map.png') -> None:
        """
        Visualize a risk map.
        
        Args:
            risk_scores: Risk scores (H, W) or (N,) - range 0~1.
            change_intensity: Change intensity (H, W) or (N,).
            health_scores: Health scores (H, W) or (N,).
            coordinates: Coordinate information (N, 2).
            image: Background image (H, W, C).
            title: Title of the plot.
            save_name: Filename to save the plot.
        """
        fig, axes = plt.subplots(2, 2, figsize=(self.figsize[0], self.figsize[1]))
        axes = axes.flatten()
        
        # 1. Risk map
        if risk_scores.ndim == 1 and coordinates is not None:
            x_coords, y_coords = coordinates[:, 0], coordinates[:, 1]
            scatter = axes[0].scatter(x_coords, y_coords, c=risk_scores, 
                                    cmap=self.risk_cmap, s=50, alpha=0.8)
        else:
            im1 = axes[0].imshow(risk_scores, cmap=self.risk_cmap, alpha=0.8)
            scatter = im1
        
        axes[0].set_title('Risk Assessment Map', fontweight='bold')
        cbar1 = plt.colorbar(scatter, ax=axes[0], shrink=0.8)
        cbar1.set_label('Risk Level (0: Low, 1: High)')
        
        # 2. Change intensity map
        if change_intensity is not None:
            if change_intensity.ndim == 1 and coordinates is not None:
                x_coords, y_coords = coordinates[:, 0], coordinates[:, 1]
                scatter2 = axes[1].scatter(x_coords, y_coords, c=change_intensity, 
                                         cmap=self.change_cmap, s=50, alpha=0.8)
            else:
                im2 = axes[1].imshow(change_intensity, cmap=self.change_cmap, alpha=0.8)
                scatter2 = im2
            
            axes[1].set_title('Change Intensity Map', fontweight='bold')
            cbar2 = plt.colorbar(scatter2, ax=axes[1], shrink=0.8)
            cbar2.set_label('Change Intensity')
        else:
            axes[1].axis('off')
        
        # 3. Health status map
        if health_scores is not None:
            if health_scores.ndim == 1 and coordinates is not None:
                x_coords, y_coords = coordinates[:, 0], coordinates[:, 1]
                scatter3 = axes[2].scatter(x_coords, y_coords, c=health_scores, 
                                         cmap=self.health_cmap, s=50, alpha=0.8)
            else:
                im3 = axes[2].imshow(health_scores, cmap=self.health_cmap, alpha=0.8)
                scatter3 = im3
            
            axes[2].set_title('Health Status Map', fontweight='bold')
            cbar3 = plt.colorbar(scatter3, ax=axes[2], shrink=0.8)
            cbar3.set_label('Health Score')
        else:
            axes[2].axis('off')
        
        # 4. Integrated risk analysis
        if change_intensity is not None and health_scores is not None:
            # Risk = Change Intensity * (1 - Health)
            integrated_risk = change_intensity * (1 - health_scores)
            
            if integrated_risk.ndim == 1 and coordinates is not None:
                x_coords, y_coords = coordinates[:, 0], coordinates[:, 1]
                scatter4 = axes[3].scatter(x_coords, y_coords, c=integrated_risk, 
                                         cmap=self.risk_cmap, s=50, alpha=0.8)
            else:
                im4 = axes[3].imshow(integrated_risk, cmap=self.risk_cmap, alpha=0.8)
                scatter4 = im4
            
            axes[3].set_title('Integrated Risk Analysis', fontweight='bold')
            cbar4 = plt.colorbar(scatter4, ax=axes[3], shrink=0.8)
            cbar4.set_label('Integrated Risk Score')
        else:
            axes[3].axis('off')
        
        # Overlay background image
        if image is not None:
            for ax in axes:
                if ax.images or ax.collections:
                    ax.imshow(image, alpha=0.2, extent=ax.get_xlim() + ax.get_ylim())
        
        plt.suptitle(title, fontsize=18, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=self.dpi, bbox_inches='tight')
        plt.show()
    
    def visualize_change_detection(self, 
                                 image1: torch.Tensor,
                                 image2: torch.Tensor,
                                 change_map: torch.Tensor,
                                 predictions: torch.Tensor,
                                 targets: torch.Tensor,
                                 titles: List[str] = None,
                                 save_name: str = 'change_detection_results.png') -> None:
        """
        Visualize change detection results.
        
        Args:
            image1: Image from the first time point (B, C, H, W).
            image2: Image from the second time point (B, C, H, W).
            change_map: Change map (B, H, W).
            predictions: Predicted results (B,).
            targets: Ground truth results (B,).
            titles: Titles for each image.
            save_name: Filename to save the plot.
        """
        batch_size = image1.shape[0]
        
        fig, axes = plt.subplots(3, batch_size, figsize=(self.figsize[0], self.figsize[1]//2))
        if batch_size == 1:
            axes = axes.reshape(-1, 1)
        
        for i in range(batch_size):
            # First time point
            img1 = image1[i].permute(1, 2, 0).cpu().numpy()
            if img1.shape[2] == 3:
                img1 = (img1 - img1.min()) / (img1.max() - img1.min())
            
            axes[0, i].imshow(img1)
            axes[0, i].set_title(f'Time 1 {titles[i] if titles else i+1}')
            axes[0, i].axis('off')
            
            # Second time point
            img2 = image2[i].permute(1, 2, 0).cpu().numpy()
            if img2.shape[2] == 3:
                img2 = (img2 - img2.min()) / (img2.max() - img2.min())
            
            axes[1, i].imshow(img2)
            axes[1, i].set_title(f'Time 2 {titles[i] if titles else i+1}')
            axes[1, i].axis('off')
            
            # Change map
            change = change_map[i].cpu().numpy()
            im = axes[2, i].imshow(change, cmap=self.change_cmap, alpha=0.8)
            axes[2, i].set_title(f'Change Map (Pred: {predictions[i].item():.2f}, GT: {targets[i].item()})')
            axes[2, i].axis('off')
            
            # Highlight change areas
            if change.max() > 0.5:  # If change is detected
                contours, _ = cv2.findContours(
                    (change > 0.5).astype(np.uint8), 
                    cv2.RETR_EXTERNAL, 
                    cv2.CHAIN_APPROX_SIMPLE
                )
                for contour in contours:
                    axes[2, i].plot(contour[:, 0, 0], contour[:, 0, 1], 'r-', linewidth=2)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=self.dpi, bbox_inches='tight')
        plt.show()
    
    def visualize_model_comparison(self, 
                                 results: Dict[str, Dict[str, float]],
                                 metrics: List[str] = None,
                                 title: str = 'Model Performance Comparison',
                                 save_name: str = 'model_comparison.png') -> None:
        """
        Visualize model performance comparison.
        
        Args:
            results: Dictionary of results for each model.
            metrics: List of metrics to compare.
            title: Title of the plot.
            save_name: Filename to save the plot.
        """
        if metrics is None:
            metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'iou', 'mean_iou']
        
        # Filter for available metrics only
        available_metrics = []
        for metric in metrics:
            if any(metric in model_results for model_results in results.values()):
                available_metrics.append(metric)
        
        if not available_metrics:
            print("No available metrics found for comparison")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=self.figsize)
        axes = axes.flatten()
        
        models = list(results.keys())
        colors = plt.cm.Set3(np.linspace(0, 1, len(models)))
        
        # 1. Bar chart
        x = np.arange(len(available_metrics))
        width = 0.8 / len(models)
        
        for i, model in enumerate(models):
            values = [results[model].get(metric, 0) for metric in available_metrics]
            axes[0].bar(x + i * width, values, width, label=model, color=colors[i], alpha=0.8)
        
        axes[0].set_xlabel('Metrics')
        axes[0].set_ylabel('Score')
        axes[0].set_title('Performance Metrics Comparison')
        axes[0].set_xticks(x + width * (len(models) - 1) / 2)
        axes[0].set_xticklabels(available_metrics, rotation=45)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 2. Radar chart
        angles = np.linspace(0, 2 * np.pi, len(available_metrics), endpoint=False).tolist()
        angles += angles[:1]  # To close the polygon
        
        for i, model in enumerate(models):
            values = [results[model].get(metric, 0) for metric in available_metrics]
            values += values[:1]  # To close the polygon
            axes[1].plot(angles, values, 'o-', linewidth=2, label=model, color=colors[i])
            axes[1].fill(angles, values, alpha=0.25, color=colors[i])
        
        axes[1].set_xticks(angles[:-1])
        axes[1].set_xticklabels(available_metrics)
        axes[1].set_ylim(0, 1)
        axes[1].set_title('Radar Chart Comparison')
        axes[1].legend()
        axes[1].grid(True)
        
        # 3. Heatmap
        data_matrix = []
        for model in models:
            row = [results[model].get(metric, 0) for metric in available_metrics]
            data_matrix.append(row)
        
        sns.heatmap(data_matrix, 
                   xticklabels=available_metrics, 
                   yticklabels=models,
                   annot=True, 
                   fmt='.3f', 
                   cmap='YlOrRd',
                   ax=axes[2])
        axes[2].set_title('Performance Heatmap')
        
        # 4. Score distribution
        all_scores = []
        model_labels = []
        for model in models:
            scores = [results[model].get(metric, 0) for metric in available_metrics]
            all_scores.extend(scores)
            model_labels.extend([model] * len(scores))
        
        import pandas as pd
        df = pd.DataFrame({'Model': model_labels, 'Score': all_scores})
        sns.boxplot(data=df, x='Model', y='Score', ax=axes[3])
        axes[3].set_title('Score Distribution by Model')
        axes[3].tick_params(axis='x', rotation=45)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=self.dpi, bbox_inches='tight')
        plt.show()
    
    def create_animation(self, 
                        images: List[np.ndarray],
                        health_scores: List[np.ndarray],
                        timestamps: List[str],
                        save_name: str = 'health_evolution.gif') -> None:
        """
        Create an animation of health changes over time.
        
        Args:
            images: List of time-series images.
            health_scores: List of time-series health scores.
            timestamps: List of timestamps.
            save_name: Filename to save the animation.
        """
        from matplotlib.animation import FuncAnimation
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        def animate(frame):
            ax1.clear()
            ax2.clear()
            
            # Original image
            ax1.imshow(images[frame])
            ax1.set_title(f'Original Image - {timestamps[frame]}')
            ax1.axis('off')
            
            # Health map
            im = ax2.imshow(health_scores[frame], cmap=self.health_cmap, alpha=0.8)
            ax2.set_title(f'Health Map - {timestamps[frame]}')
            ax2.axis('off')
            
            # Colorbar
            if frame == 0:
                plt.colorbar(im, ax=ax2, shrink=0.8, label='Health Score')
        
        anim = FuncAnimation(fig, animate, frames=len(images), interval=1000, repeat=True)
        anim.save(self.save_dir / save_name, writer='pillow', fps=1)
        plt.show()
        
        print(f"Animation saved as {save_name}")

def test_visualizer():
    """Test the visualizer tool"""
    print("Testing Coral Visualizer...")
    
    visualizer = CoralVisualizer()
    
    # Create dummy data
    health_scores = np.random.rand(100, 100)
    risk_scores = np.random.rand(100, 100)
    change_intensity = np.random.rand(100, 100)
    
    # Test health heatmap
    visualizer.visualize_health_heatmap(health_scores, title="Test Health Heatmap")
    
    # Test risk map
    visualizer.visualize_risk_map(risk_scores, change_intensity, health_scores, 
                                title="Test Risk Map")
    
    # Test model comparison
    results = {
        'U-Net': {'accuracy': 0.85, 'precision': 0.82, 'recall': 0.88, 'f1_score': 0.85},
        'UNet++': {'accuracy': 0.87, 'precision': 0.85, 'recall': 0.89, 'f1_score': 0.87},
        'Siamese CNN': {'accuracy': 0.83, 'precision': 0.80, 'recall': 0.86, 'f1_score': 0.83}
    }
    visualizer.visualize_model_comparison(results, title="Test Model Comparison")
    
    print("Visualization tests completed!")

if __name__ == "__main__":
    test_visualizer()

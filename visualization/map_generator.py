# visualization/map_generator.py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import cv2
from typing import Dict, List, Tuple, Optional, Union
import torch
from pathlib import Path

class HealthMapGenerator:
    """Health map generator"""
    
    def __init__(self, 
                 image_size: Tuple[int, int] = (512, 512),
                 colormap: str = 'coral_health'):
        self.image_size = image_size
        self.colormap = colormap
        self._setup_colormap()
    
    def _setup_colormap(self):
        """Set up a custom colormap for health"""
        colors = ['#FF0000', '#FFA500', '#FFFF00', '#90EE90', '#00FF00']
        self.health_cmap = LinearSegmentedColormap.from_list('coral_health', colors)
    
    def generate_health_map(self, 
                          health_scores: np.ndarray,
                          coordinates: Optional[np.ndarray] = None,
                          background_image: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Generate a health map.
        
        Args:
            health_scores: Health scores (H, W) or (N,).
            coordinates: Coordinate information (N, 2) - if health_scores is 1D.
            background_image: Background image (H, W, C).
            
        Returns:
            Health map (H, W, 3).
        """
        if health_scores.ndim == 1 and coordinates is not None:
            # Convert 1D scores to a 2D grid
            health_map = self._interpolate_to_grid(health_scores, coordinates)
        else:
            health_map = health_scores
        
        # Apply colormap
        colored_map = self.health_cmap(health_map)[:, :, :3]
        
        # Composite with background image
        if background_image is not None:
            # Resize background image
            if background_image.shape[:2] != health_map.shape:
                background_image = cv2.resize(background_image, 
                                            (health_map.shape[1], health_map.shape[0]))
            
            # Alpha blending
            alpha = 0.7
            colored_map = alpha * colored_map + (1 - alpha) * background_image
        
        return (colored_map * 255).astype(np.uint8)
    
    def _interpolate_to_grid(self, 
                           values: np.ndarray, 
                           coordinates: np.ndarray) -> np.ndarray:
        """Interpolate 1D values to a 2D grid"""
        from scipy.interpolate import griddata
        
        x_coords, y_coords = coordinates[:, 0], coordinates[:, 1]
        x_min, x_max = x_coords.min(), x_coords.max()
        y_min, y_max = y_coords.min(), y_coords.max()
        
        # Create grid
        x_grid = np.linspace(x_min, x_max, self.image_size[1])
        y_grid = np.linspace(y_min, y_max, self.image_size[0])
        X, Y = np.meshgrid(x_grid, y_grid)
        
        # Interpolate
        Z = griddata(coordinates, values, (X, Y), method='cubic', fill_value=0)
        
        return Z
    
    def add_health_legend(self, ax, position: str = 'right'):
        """Add a health legend"""
        legend_elements = [
            patches.Patch(color='#FF0000', label='Critical (0.0-0.2)'),
            patches.Patch(color='#FFA500', label='Poor (0.2-0.4)'),
            patches.Patch(color='#FFFF00', label='Fair (0.4-0.6)'),
            patches.Patch(color='#90EE90', label='Good (0.6-0.8)'),
            patches.Patch(color='#00FF00', label='Excellent (0.8-1.0)')
        ]
        
        if position == 'right':
            ax.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1, 0.5))
        else:
            ax.legend(handles=legend_elements, loc='upper right')

class RiskMapGenerator:
    """Risk map generator"""
    
    def __init__(self, 
                 image_size: Tuple[int, int] = (512, 512),
                 colormap: str = 'coral_risk'):
        self.image_size = image_size
        self.colormap = colormap
        self._setup_colormap()
    
    def _setup_colormap(self):
        """Set up a custom colormap for risk"""
        colors = ['#0000FF', '#00FFFF', '#FFFF00', '#FFA500', '#FF0000']
        self.risk_cmap = LinearSegmentedColormap.from_list('coral_risk', colors)
    
    def generate_risk_map(self, 
                          risk_scores: np.ndarray,
                          coordinates: Optional[np.ndarray] = None,
                          background_image: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Generate a risk map.
        
        Args:
            risk_scores: Risk scores (H, W) or (N,).
            coordinates: Coordinate information (N, 2) - if risk_scores is 1D.
            background_image: Background image (H, W, C).
            
        Returns:
            Risk map (H, W, 3).
        """
        if risk_scores.ndim == 1 and coordinates is not None:
            # Convert 1D scores to a 2D grid
            risk_map = self._interpolate_to_grid(risk_scores, coordinates)
        else:
            risk_map = risk_scores
        
        # Apply colormap
        colored_map = self.risk_cmap(risk_map)[:, :, :3]
        
        # Composite with background image
        if background_image is not None:
            # Resize background image
            if background_image.shape[:2] != risk_map.shape:
                background_image = cv2.resize(background_image, 
                                            (risk_map.shape[1], risk_map.shape[0]))
            
            # Alpha blending
            alpha = 0.7
            colored_map = alpha * colored_map + (1 - alpha) * background_image
        
        return (colored_map * 255).astype(np.uint8)
    
    def _interpolate_to_grid(self, 
                           values: np.ndarray, 
                           coordinates: np.ndarray) -> np.ndarray:
        """Interpolate 1D values to a 2D grid"""
        from scipy.interpolate import griddata
        
        x_coords, y_coords = coordinates[:, 0], coordinates[:, 1]
        x_min, x_max = x_coords.min(), x_coords.max()
        y_min, y_max = y_coords.min(), y_coords.max()
        
        # Create grid
        x_grid = np.linspace(x_min, x_max, self.image_size[1])
        y_grid = np.linspace(y_min, y_max, self.image_size[0])
        X, Y = np.meshgrid(x_grid, y_grid)
        
        # Interpolate
        Z = griddata(coordinates, values, (X, Y), method='cubic', fill_value=0)
        
        return Z
    
    def add_risk_legend(self, ax, position: str = 'right'):
        """Add a risk legend"""
        legend_elements = [
            patches.Patch(color='#0000FF', label='Low (0.0-0.2)'),
            patches.Patch(color='#00FFFF', label='Moderate (0.2-0.4)'),
            patches.Patch(color='#FFFF00', label='High (0.4-0.6)'),
            patches.Patch(color='#FFA500', label='Very High (0.6-0.8)'),
            patches.Patch(color='#FF0000', label='Critical (0.8-1.0)')
        ]
        
        if position == 'right':
            ax.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1, 0.5))
        else:
            ax.legend(handles=legend_elements, loc='upper right')

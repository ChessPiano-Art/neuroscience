"""
Statistical plotting utilities for neuroscience data.
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from typing import Dict, List, Optional


class StatisticalPlotter:
    """
    Statistical plotting utilities for neuroscience data.
    """
    
    def __init__(self, style: str = 'whitegrid'):
        """
        Initialize statistical plotter.
        
        Args:
            style: Seaborn style
        """
        sns.set_style(style)
    
    def plot_distribution(self, data: np.ndarray, title: str = "Data Distribution") -> None:
        """
        Plot data distribution with histogram and KDE.
        
        Args:
            data: Input data
            title: Plot title
        """
        plt.figure(figsize=(10, 6))
        sns.histplot(data, kde=True, stat='density')
        plt.title(title)
        plt.xlabel('Value')
        plt.ylabel('Density')
        plt.show()
    
    def plot_correlation_matrix(self, correlation_matrix: np.ndarray, 
                               labels: Optional[List[str]] = None) -> None:
        """
        Plot correlation matrix as heatmap.
        
        Args:
            correlation_matrix: Correlation matrix
            labels: Labels for axes
        """
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', 
                   center=0, xticklabels=labels, yticklabels=labels)
        plt.title('Correlation Matrix')
        plt.show()
    
    def plot_box_comparison(self, groups: Dict[str, np.ndarray], 
                           title: str = "Group Comparison") -> None:
        """
        Plot box plots for group comparison.
        
        Args:
            groups: Dictionary of group data
            title: Plot title
        """
        data = []
        labels = []
        
        for group_name, group_data in groups.items():
            data.extend(group_data)
            labels.extend([group_name] * len(group_data))
        
        plt.figure(figsize=(10, 6))
        sns.boxplot(x=labels, y=data)
        plt.title(title)
        plt.ylabel('Value')
        plt.show()

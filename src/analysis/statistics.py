"""
Statistical analysis utilities for neuroscience data.
"""

import numpy as np
from scipy import stats
from typing import Dict, Tuple, List


class StatisticalAnalyzer:
    """
    Statistical analysis methods for neuroscience data.
    """
    
    def __init__(self, data: np.ndarray):
        """
        Initialize statistical analyzer.
        
        Args:
            data: Input data for analysis
        """
        self.data = data
    
    def descriptive_statistics(self) -> Dict[str, float]:
        """
        Compute descriptive statistics.
        
        Returns:
            Dictionary of descriptive statistics
        """
        return {
            'mean': np.mean(self.data),
            'median': np.median(self.data),
            'std': np.std(self.data),
            'variance': np.var(self.data),
            'min': np.min(self.data),
            'max': np.max(self.data),
            'q25': np.percentile(self.data, 25),
            'q75': np.percentile(self.data, 75)
        }
    
    def normality_test(self) -> Dict[str, float]:
        """
        Test for normality using Shapiro-Wilk test.
        
        Returns:
            Test statistic and p-value
        """
        statistic, p_value = stats.shapiro(self.data.flatten())
        return {
            'statistic': statistic,
            'p_value': p_value,
            'is_normal': p_value > 0.05
        }
    
    def compare_groups(self, group1: np.ndarray, group2: np.ndarray) -> Dict[str, float]:
        """
        Compare two groups using t-test.
        
        Args:
            group1: First group data
            group2: Second group data
            
        Returns:
            T-test results
        """
        statistic, p_value = stats.ttest_ind(group1, group2)
        return {
            'statistic': statistic,
            'p_value': p_value,
            'significant': p_value < 0.05
        }

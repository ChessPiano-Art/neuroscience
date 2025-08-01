"""
Feature extraction utilities for neuroscience data.
"""

import numpy as np
from typing import Dict, List


class FeatureExtractor:
    """
    Extract features from neuroscience signals.
    """
    
    def extract_statistical_features(self, data: np.ndarray) -> Dict[str, float]:
        """
        Extract basic statistical features from signal.
        
        Args:
            data: Input signal data
            
        Returns:
            Dictionary of statistical features
        """
        return {
            'mean': np.mean(data),
            'std': np.std(data),
            'variance': np.var(data),
            'skewness': self._skewness(data),
            'kurtosis': self._kurtosis(data),
            'rms': np.sqrt(np.mean(data**2)),
            'peak_to_peak': np.ptp(data)
        }
    
    def _skewness(self, data: np.ndarray) -> float:
        """Calculate skewness of the data."""
        mean = np.mean(data)
        std = np.std(data)
        return np.mean(((data - mean) / std) ** 3)
    
    def _kurtosis(self, data: np.ndarray) -> float:
        """Calculate kurtosis of the data."""
        mean = np.mean(data)
        std = np.std(data)
        return np.mean(((data - mean) / std) ** 4) - 3

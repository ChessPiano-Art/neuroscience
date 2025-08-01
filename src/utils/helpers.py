"""
Helper functions for neuroscience data processing.
"""

import numpy as np
from typing import Tuple, Any


def generate_synthetic_data(n_channels: int = 4, n_samples: int = 10000, 
                          sampling_rate: float = 1000.0, 
                          noise_level: float = 0.1) -> Tuple[np.ndarray, dict]:
    """
    Generate synthetic neuroscience data for testing and examples.
    
    Args:
        n_channels: Number of channels
        n_samples: Number of time samples
        sampling_rate: Sampling rate in Hz
        noise_level: Noise level (0-1)
        
    Returns:
        Synthetic data and metadata
    """
    time = np.arange(n_samples) / sampling_rate
    
    data = np.zeros((n_channels, n_samples))
    
    for i in range(n_channels):
        signal_freq = 10 + i * 5
        signal = np.sin(2 * np.pi * signal_freq * time)
        
        alpha_freq = 10
        alpha_component = 0.5 * np.sin(2 * np.pi * alpha_freq * time)
        
        noise = noise_level * np.random.randn(n_samples)
        
        data[i] = signal + alpha_component + noise
    
    metadata = {
        'n_channels': n_channels,
        'n_samples': n_samples,
        'sampling_rate': sampling_rate,
        'duration': n_samples / sampling_rate,
        'noise_level': noise_level,
        'synthetic': True
    }
    
    return data, metadata


def validate_input(data: Any, expected_type: type = np.ndarray, 
                  min_dims: int = 1) -> bool:
    """
    Validate input data for neuroscience processing.
    
    Args:
        data: Input data to validate
        expected_type: Expected data type
        min_dims: Minimum number of dimensions
        
    Returns:
        True if valid, False otherwise
    """
    if not isinstance(data, expected_type):
        return False
        
    if hasattr(data, 'ndim') and data.ndim < min_dims:
        return False
        
    if hasattr(data, 'size') and data.size == 0:
        return False
        
    return True

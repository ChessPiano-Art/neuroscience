"""
Signal processing utilities for neuroscience data.
"""

import numpy as np
from scipy import signal
from typing import Tuple, Optional


class SignalProcessor:
    """
    Signal processing utilities for neuroscience data.
    """
    
    def __init__(self, sampling_rate: float = 1000.0):
        """
        Initialize the signal processor.
        
        Args:
            sampling_rate: Sampling rate in Hz
        """
        self.sampling_rate = sampling_rate
    
    def bandpass_filter(self, data: np.ndarray, low_freq: float, 
                       high_freq: float, order: int = 4) -> np.ndarray:
        """
        Apply bandpass filter to signal.
        
        Args:
            data: Input signal data
            low_freq: Low cutoff frequency
            high_freq: High cutoff frequency
            order: Filter order
            
        Returns:
            Filtered signal
        """
        nyquist = self.sampling_rate / 2
        low = low_freq / nyquist
        high = high_freq / nyquist
        
        sos = signal.butter(order, [low, high], btype='band', output='sos')
        filtered_data = signal.sosfilt(sos, data)
        
        return filtered_data
    
    def notch_filter(self, data: np.ndarray, freq: float = 50.0, 
                    quality: float = 30.0) -> np.ndarray:
        """
        Apply notch filter to remove line noise.
        
        Args:
            data: Input signal data
            freq: Frequency to remove (default 50Hz)
            quality: Quality factor
            
        Returns:
            Filtered signal
        """
        sos = signal.iirnotch(freq, quality, self.sampling_rate, output='sos')
        filtered_data = signal.sosfilt(sos, data)
        
        return filtered_data

"""
Time series analysis for neuroscience data.
"""

import numpy as np
from scipy import signal
from typing import Dict, Tuple


class TimeSeriesAnalyzer:
    """
    Time series analysis methods for neuroscience data.
    """
    
    def __init__(self, data: np.ndarray, sampling_rate: float = 1000.0):
        """
        Initialize time series analyzer.
        
        Args:
            data: Time series data
            sampling_rate: Sampling rate in Hz
        """
        self.data = data
        self.sampling_rate = sampling_rate
    
    def detect_peaks(self, height: float = None, distance: int = None) -> Dict[str, np.ndarray]:
        """
        Detect peaks in the time series.
        
        Args:
            height: Minimum peak height
            distance: Minimum distance between peaks
            
        Returns:
            Peak indices and properties
        """
        peaks, properties = signal.find_peaks(
            self.data, 
            height=height, 
            distance=distance
        )
        
        return {
            'peak_indices': peaks,
            'peak_heights': self.data[peaks],
            'peak_times': peaks / self.sampling_rate
        }
    
    def compute_autocorrelation(self, max_lag: int = None) -> Dict[str, np.ndarray]:
        """
        Compute autocorrelation function.
        
        Args:
            max_lag: Maximum lag to compute
            
        Returns:
            Autocorrelation and lags
        """
        if max_lag is None:
            max_lag = len(self.data) // 4
            
        autocorr = np.correlate(self.data, self.data, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        autocorr = autocorr[:max_lag] / autocorr[0]
        
        lags = np.arange(max_lag) / self.sampling_rate
        
        return {
            'autocorrelation': autocorr,
            'lags': lags
        }

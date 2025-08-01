"""
Connectivity analysis for neuroscience data.
"""

import numpy as np
from scipy import signal
from typing import Dict, Tuple


class ConnectivityAnalyzer:
    """
    Analyze connectivity between neural signals.
    """
    
    def __init__(self, data: np.ndarray, sampling_rate: float = 1000.0):
        """
        Initialize connectivity analyzer.
        
        Args:
            data: Multi-channel signal data (channels x time)
            sampling_rate: Sampling rate in Hz
        """
        self.data = data
        self.sampling_rate = sampling_rate
        self.n_channels = data.shape[0]
    
    def compute_coherence(self) -> Dict[str, np.ndarray]:
        """
        Compute coherence between all channel pairs.
        
        Returns:
            Dictionary containing coherence matrix and frequencies
        """
        coherence_matrix = np.zeros((self.n_channels, self.n_channels, 129))
        
        for i in range(self.n_channels):
            for j in range(i, self.n_channels):
                f, Cxy = signal.coherence(
                    self.data[i], self.data[j], 
                    fs=self.sampling_rate
                )
                coherence_matrix[i, j] = Cxy
                coherence_matrix[j, i] = Cxy
        
        return {
            'coherence_matrix': coherence_matrix,
            'frequencies': f
        }
    
    def compute_correlation(self) -> np.ndarray:
        """
        Compute Pearson correlation between channels.
        
        Returns:
            Correlation matrix
        """
        return np.corrcoef(self.data)

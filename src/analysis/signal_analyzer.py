"""
Signal analysis utilities for neuroscience data.
"""

import numpy as np
import pandas as pd
from scipy import signal, stats
from typing import Dict, Any, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class SignalAnalyzer:
    """
    Comprehensive signal analysis for neuroscience data.
    
    Provides methods for:
    - Power spectral density analysis
    - Time-frequency analysis
    - Signal filtering
    - Event detection
    """
    
    def __init__(self, data: np.ndarray, sampling_rate: float = 1000.0):
        """
        Initialize the signal analyzer.
        
        Args:
            data: Input signal data (channels x time)
            sampling_rate: Sampling rate in Hz
        """
        self.data = np.atleast_2d(data)
        self.sampling_rate = sampling_rate
        self.n_channels, self.n_samples = self.data.shape
        
    def run_analysis(self) -> Dict[str, Any]:
        """
        Run comprehensive signal analysis.
        
        Returns:
            Dictionary containing analysis results
        """
        results = {}
        
        results['signal_properties'] = self._compute_signal_properties()
        results['psd'] = self._compute_psd()
        results['spectrogram'] = self._compute_spectrogram()
        results['band_power'] = self._compute_band_power()
        
        return results
    
    def _compute_signal_properties(self) -> Dict[str, Any]:
        """Compute basic signal properties."""
        return {
            'mean': np.mean(self.data, axis=1),
            'std': np.std(self.data, axis=1),
            'rms': np.sqrt(np.mean(self.data**2, axis=1)),
            'peak_to_peak': np.ptp(self.data, axis=1),
            'duration': self.n_samples / self.sampling_rate
        }
    
    def _compute_psd(self) -> Dict[str, np.ndarray]:
        """Compute power spectral density using Welch's method."""
        freqs, psd = signal.welch(
            self.data, 
            fs=self.sampling_rate,
            nperseg=min(self.n_samples // 4, 1024)
        )
        
        return {
            'frequencies': freqs,
            'power': psd
        }
    
    def _compute_spectrogram(self) -> Dict[str, np.ndarray]:
        """Compute time-frequency representation."""
        f, t, Sxx = signal.spectrogram(
            self.data[0],
            fs=self.sampling_rate,
            nperseg=min(self.n_samples // 8, 256)
        )
        
        return {
            'frequencies': f,
            'times': t,
            'spectrogram': Sxx
        }
    
    def _compute_band_power(self) -> Dict[str, np.ndarray]:
        """Compute power in standard frequency bands."""
        bands = {
            'delta': (0.5, 4),
            'theta': (4, 8),
            'alpha': (8, 13),
            'beta': (13, 30),
            'gamma': (30, 100)
        }
        
        freqs, psd = signal.welch(self.data, fs=self.sampling_rate)
        band_power = {}
        
        for band_name, (low, high) in bands.items():
            idx = (freqs >= low) & (freqs <= high)
            band_power[band_name] = np.trapz(psd[:, idx], freqs[idx], axis=1)
            
        return band_power
    
    def filter_signal(self, low_freq: float, high_freq: float, 
                     filter_type: str = 'bandpass') -> np.ndarray:
        """
        Apply frequency filtering to the signal.
        
        Args:
            low_freq: Low cutoff frequency
            high_freq: High cutoff frequency  
            filter_type: Type of filter ('bandpass', 'lowpass', 'highpass')
            
        Returns:
            Filtered signal
        """
        nyquist = self.sampling_rate / 2
        
        if filter_type == 'bandpass':
            sos = signal.butter(4, [low_freq/nyquist, high_freq/nyquist], 
                              btype='band', output='sos')
        elif filter_type == 'lowpass':
            sos = signal.butter(4, high_freq/nyquist, btype='low', output='sos')
        elif filter_type == 'highpass':
            sos = signal.butter(4, low_freq/nyquist, btype='high', output='sos')
        else:
            raise ValueError(f"Unknown filter type: {filter_type}")
            
        filtered_data = signal.sosfilt(sos, self.data, axis=1)
        return filtered_data

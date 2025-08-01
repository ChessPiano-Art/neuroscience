"""
Quality control utilities for neuroscience data.
"""

import numpy as np
from typing import Dict, List, Tuple


class QualityController:
    """
    Quality control and artifact detection for neuroscience data.
    """
    
    def detect_artifacts(self, data: np.ndarray, 
                        threshold: float = 3.0) -> Dict[str, List[int]]:
        """
        Detect artifacts in the signal using statistical thresholds.
        
        Args:
            data: Input signal data
            threshold: Z-score threshold for artifact detection
            
        Returns:
            Dictionary containing artifact indices
        """
        z_scores = np.abs((data - np.mean(data)) / np.std(data))
        artifacts = np.where(z_scores > threshold)[0]
        
        return {
            'artifact_indices': artifacts.tolist(),
            'artifact_count': len(artifacts),
            'artifact_percentage': (len(artifacts) / len(data)) * 100
        }
    
    def assess_signal_quality(self, data: np.ndarray) -> Dict[str, float]:
        """
        Assess overall signal quality metrics.
        
        Args:
            data: Input signal data
            
        Returns:
            Dictionary of quality metrics
        """
        return {
            'snr_estimate': self._estimate_snr(data),
            'signal_variance': np.var(data),
            'zero_crossings': self._count_zero_crossings(data),
            'dynamic_range': np.ptp(data)
        }
    
    def _estimate_snr(self, data: np.ndarray) -> float:
        """Estimate signal-to-noise ratio."""
        signal_power = np.mean(data**2)
        noise_power = np.var(np.diff(data))
        return 10 * np.log10(signal_power / noise_power) if noise_power > 0 else float('inf')
    
    def _count_zero_crossings(self, data: np.ndarray) -> int:
        """Count zero crossings in the signal."""
        return len(np.where(np.diff(np.signbit(data)))[0])

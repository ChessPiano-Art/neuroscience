"""
Analysis modules for neuroscience data.

This module provides:
- Statistical analysis methods
- Time series analysis
- Connectivity analysis
- Population dynamics analysis
"""

from .signal_analyzer import SignalAnalyzer
from .connectivity import ConnectivityAnalyzer
from .statistics import StatisticalAnalyzer
from .time_series import TimeSeriesAnalyzer

__all__ = [
    "SignalAnalyzer",
    "ConnectivityAnalyzer",
    "StatisticalAnalyzer", 
    "TimeSeriesAnalyzer"
]

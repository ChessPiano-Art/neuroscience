"""
Visualization utilities for neuroscience data.

This module provides:
- Interactive plotting utilities
- Brain visualization tools
- Time series plotting
- Statistical visualization
"""

from .brain_plotter import BrainPlotter
from .signal_plotter import SignalPlotter
from .statistical_plots import StatisticalPlotter

__all__ = [
    "BrainPlotter",
    "SignalPlotter",
    "StatisticalPlotter"
]

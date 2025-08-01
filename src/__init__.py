"""
Neuroscience Research Platform

A comprehensive toolkit for neuroscience data analysis, modeling, and visualization.
"""

__version__ = "0.1.0"
__author__ = "ChessPiano-Art"

from . import preprocessing
from . import analysis
from . import modeling
from . import visualization
from . import utils

__all__ = [
    "preprocessing",
    "analysis", 
    "modeling",
    "visualization",
    "utils"
]

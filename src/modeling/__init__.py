"""
Modeling framework for neuroscience applications.

This module provides:
- Neural network models
- Computational neuroscience models
- Machine learning pipelines
- Model validation and evaluation
"""

from .neural_networks import NeuralNetworkModel
from .computational_models import ComputationalModel
from .ml_pipeline import MLPipeline

__all__ = [
    "NeuralNetworkModel",
    "ComputationalModel",
    "MLPipeline"
]

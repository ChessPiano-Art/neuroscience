"""
Neural network models for neuroscience applications.
"""

import numpy as np
from sklearn.neural_network import MLPRegressor, MLPClassifier
from typing import Dict, Any, Tuple


class NeuralNetworkModel:
    """
    Neural network models for neuroscience data analysis.
    """
    
    def __init__(self, model_type: str = 'regression', **kwargs):
        """
        Initialize neural network model.
        
        Args:
            model_type: Type of model ('regression' or 'classification')
            **kwargs: Additional parameters for the model
        """
        self.model_type = model_type
        
        if model_type == 'regression':
            self.model = MLPRegressor(**kwargs)
        elif model_type == 'classification':
            self.model = MLPClassifier(**kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """
        Train the neural network model.
        
        Args:
            X: Input features
            y: Target values
            
        Returns:
            Training results
        """
        self.model.fit(X, y)
        
        score = self.model.score(X, y)
        
        return {
            'training_score': score,
            'n_iterations': self.model.n_iter_,
            'loss': self.model.loss_
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the trained model.
        
        Args:
            X: Input features
            
        Returns:
            Predictions
        """
        return self.model.predict(X)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model performance.
        
        Args:
            X: Input features
            y: True target values
            
        Returns:
            Evaluation metrics
        """
        predictions = self.predict(X)
        score = self.model.score(X, y)
        
        if self.model_type == 'regression':
            mse = np.mean((predictions - y) ** 2)
            return {
                'r2_score': score,
                'mse': mse,
                'rmse': np.sqrt(mse)
            }
        else:
            accuracy = score
            return {
                'accuracy': accuracy
            }

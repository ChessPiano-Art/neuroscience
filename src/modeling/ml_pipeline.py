"""
Machine learning pipeline for neuroscience data.
"""

import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from typing import Dict, Any, Tuple


class MLPipeline:
    """
    Machine learning pipeline for neuroscience data analysis.
    """
    
    def __init__(self, task_type: str = 'classification'):
        """
        Initialize ML pipeline.
        
        Args:
            task_type: Type of ML task ('classification' or 'regression')
        """
        self.task_type = task_type
        self.scaler = StandardScaler()
        
        if task_type == 'classification':
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        elif task_type == 'regression':
            self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        else:
            raise ValueError(f"Unknown task type: {task_type}")
    
    def preprocess_data(self, X: np.ndarray, y: np.ndarray, 
                       test_size: float = 0.2) -> Tuple[np.ndarray, ...]:
        """
        Preprocess data for machine learning.
        
        Args:
            X: Input features
            y: Target values
            test_size: Fraction of data for testing
            
        Returns:
            Preprocessed train/test splits
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train_and_evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """
        Train and evaluate the ML model.
        
        Args:
            X: Input features
            y: Target values
            
        Returns:
            Training and evaluation results
        """
        X_train, X_test, y_train, y_test = self.preprocess_data(X, y)
        
        self.model.fit(X_train, y_train)
        
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=5)
        
        feature_importance = self.model.feature_importances_
        
        return {
            'train_score': train_score,
            'test_score': test_score,
            'cv_mean': np.mean(cv_scores),
            'cv_std': np.std(cv_scores),
            'feature_importance': feature_importance
        }

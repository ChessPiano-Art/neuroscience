"""
Tests for preprocessing modules.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile

from src.preprocessing import DataLoader, SignalProcessor, FeatureExtractor, QualityController
from src.utils.helpers import generate_synthetic_data


class TestDataLoader:
    """Test DataLoader functionality."""
    
    def test_csv_loading(self):
        """Test loading CSV data."""
        data, _ = generate_synthetic_data(n_channels=4, n_samples=1000)
        df = pd.DataFrame(data.T, columns=[f'Ch_{i}' for i in range(4)])
        
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            df.to_csv(f.name)
            
            loader = DataLoader(f.name)
            result = loader.load_and_preprocess()
            
            assert 'data' in result
            assert 'metadata' in result
            assert result['metadata']['format'] == 'csv'
            
        Path(f.name).unlink()  # Clean up
    
    def test_validation(self):
        """Test data validation."""
        data, _ = generate_synthetic_data(n_channels=2, n_samples=100)
        df = pd.DataFrame(data.T)
        
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            df.to_csv(f.name)
            
            loader = DataLoader(f.name)
            result = loader.load_and_preprocess()
            
            assert result['metadata']['validation_passed'] == True
            
        Path(f.name).unlink()


class TestSignalProcessor:
    """Test SignalProcessor functionality."""
    
    def test_bandpass_filter(self):
        """Test bandpass filtering."""
        processor = SignalProcessor(sampling_rate=1000.0)
        data = np.random.randn(1000)
        
        filtered = processor.bandpass_filter(data, 10, 50)
        
        assert filtered.shape == data.shape
        assert not np.array_equal(filtered, data)
    
    def test_notch_filter(self):
        """Test notch filtering."""
        processor = SignalProcessor(sampling_rate=1000.0)
        data = np.random.randn(1000)
        
        filtered = processor.notch_filter(data, freq=50.0)
        
        assert filtered.shape == data.shape


class TestFeatureExtractor:
    """Test FeatureExtractor functionality."""
    
    def test_statistical_features(self):
        """Test statistical feature extraction."""
        extractor = FeatureExtractor()
        data = np.random.randn(1000)
        
        features = extractor.extract_statistical_features(data)
        
        expected_features = ['mean', 'std', 'variance', 'skewness', 'kurtosis', 'rms', 'peak_to_peak']
        for feature in expected_features:
            assert feature in features
            assert isinstance(features[feature], (int, float))


class TestQualityController:
    """Test QualityController functionality."""
    
    def test_artifact_detection(self):
        """Test artifact detection."""
        qc = QualityController()
        
        data = np.random.randn(1000)
        data[500:510] = 10  # Add artifact
        
        artifacts = qc.detect_artifacts(data, threshold=3.0)
        
        assert 'artifact_indices' in artifacts
        assert 'artifact_count' in artifacts
        assert 'artifact_percentage' in artifacts
        assert artifacts['artifact_count'] > 0
    
    def test_signal_quality(self):
        """Test signal quality assessment."""
        qc = QualityController()
        data = np.random.randn(1000)
        
        quality = qc.assess_signal_quality(data)
        
        expected_metrics = ['snr_estimate', 'signal_variance', 'zero_crossings', 'dynamic_range']
        for metric in expected_metrics:
            assert metric in quality

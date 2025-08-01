"""
Tests for utility modules.
"""

import pytest
import numpy as np
import tempfile
from pathlib import Path

from src.utils.helpers import generate_synthetic_data, validate_input
from src.utils.config import get_default_config, save_config, load_config
from src.utils.io_utils import save_results, load_results


class TestHelpers:
    """Test helper functions."""
    
    def test_generate_synthetic_data(self):
        """Test synthetic data generation."""
        data, metadata = generate_synthetic_data(
            n_channels=4,
            n_samples=1000,
            sampling_rate=500.0,
            noise_level=0.1
        )
        
        assert data.shape == (4, 1000)
        assert metadata['n_channels'] == 4
        assert metadata['n_samples'] == 1000
        assert metadata['sampling_rate'] == 500.0
        assert metadata['synthetic'] == True
    
    def test_validate_input(self):
        """Test input validation."""
        data = np.random.randn(100, 10)
        assert validate_input(data, np.ndarray, min_dims=2) == True
        
        assert validate_input([1, 2, 3], np.ndarray) == False
        
        data_1d = np.random.randn(100)
        assert validate_input(data_1d, np.ndarray, min_dims=2) == False
        
        empty_data = np.array([])
        assert validate_input(empty_data, np.ndarray) == False


class TestConfig:
    """Test configuration utilities."""
    
    def test_default_config(self):
        """Test default configuration."""
        config = get_default_config()
        
        assert 'preprocessing' in config
        assert 'analysis' in config
        assert 'visualization' in config
        assert config['preprocessing']['sampling_rate'] == 1000.0
    
    def test_save_load_config(self):
        """Test saving and loading configuration."""
        config = {'test': 'value', 'number': 42}
        
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            save_config(config, f.name)
            loaded_config = load_config(f.name)
            
            assert loaded_config == config
            
        Path(f.name).unlink()


class TestIOUtils:
    """Test I/O utilities."""
    
    def test_save_load_results(self):
        """Test saving and loading results."""
        results = {
            'data': np.random.randn(10, 5),
            'metadata': {'test': True},
            'values': [1, 2, 3, 4, 5]
        }
        
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            save_results(results, f.name, format='pickle')
            loaded_results = load_results(f.name, format='pickle')
            
            assert np.array_equal(loaded_results['data'], results['data'])
            assert loaded_results['metadata'] == results['metadata']
            assert loaded_results['values'] == results['values']
            
        Path(f.name).unlink()

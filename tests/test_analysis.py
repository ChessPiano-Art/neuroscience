"""
Tests for analysis modules.
"""

import pytest
import numpy as np

from src.analysis import SignalAnalyzer, ConnectivityAnalyzer, StatisticalAnalyzer, TimeSeriesAnalyzer
from src.utils.helpers import generate_synthetic_data


class TestSignalAnalyzer:
    """Test SignalAnalyzer functionality."""
    
    def test_signal_analysis(self):
        """Test comprehensive signal analysis."""
        data, metadata = generate_synthetic_data(n_channels=4, n_samples=2000)
        analyzer = SignalAnalyzer(data, sampling_rate=metadata['sampling_rate'])
        
        results = analyzer.run_analysis()
        
        assert 'signal_properties' in results
        assert 'psd' in results
        assert 'spectrogram' in results
        assert 'band_power' in results
    
    def test_filtering(self):
        """Test signal filtering."""
        data, metadata = generate_synthetic_data(n_channels=2, n_samples=1000)
        analyzer = SignalAnalyzer(data, sampling_rate=metadata['sampling_rate'])
        
        filtered = analyzer.filter_signal(8, 13, 'bandpass')
        
        assert filtered.shape == data.shape
        assert not np.array_equal(filtered, data)


class TestConnectivityAnalyzer:
    """Test ConnectivityAnalyzer functionality."""
    
    def test_correlation(self):
        """Test correlation analysis."""
        data, metadata = generate_synthetic_data(n_channels=4, n_samples=1000)
        analyzer = ConnectivityAnalyzer(data, sampling_rate=metadata['sampling_rate'])
        
        correlation = analyzer.compute_correlation()
        
        assert correlation.shape == (4, 4)
        assert np.allclose(np.diag(correlation), 1.0)  # Self-correlation should be 1


class TestStatisticalAnalyzer:
    """Test StatisticalAnalyzer functionality."""
    
    def test_descriptive_statistics(self):
        """Test descriptive statistics."""
        data = np.random.randn(1000)
        analyzer = StatisticalAnalyzer(data)
        
        stats = analyzer.descriptive_statistics()
        
        expected_stats = ['mean', 'median', 'std', 'variance', 'min', 'max', 'q25', 'q75']
        for stat in expected_stats:
            assert stat in stats
    
    def test_normality_test(self):
        """Test normality testing."""
        data = np.random.randn(100)
        analyzer = StatisticalAnalyzer(data)
        
        result = analyzer.normality_test()
        
        assert 'statistic' in result
        assert 'p_value' in result
        assert 'is_normal' in result


class TestTimeSeriesAnalyzer:
    """Test TimeSeriesAnalyzer functionality."""
    
    def test_peak_detection(self):
        """Test peak detection."""
        t = np.linspace(0, 10, 1000)
        signal = np.sin(2 * np.pi * t) + 0.1 * np.random.randn(1000)
        
        analyzer = TimeSeriesAnalyzer(signal, sampling_rate=100.0)
        peaks = analyzer.detect_peaks(height=0.5)
        
        assert 'peak_indices' in peaks
        assert 'peak_heights' in peaks
        assert 'peak_times' in peaks
    
    def test_autocorrelation(self):
        """Test autocorrelation computation."""
        data = np.random.randn(1000)
        analyzer = TimeSeriesAnalyzer(data, sampling_rate=1000.0)
        
        autocorr = analyzer.compute_autocorrelation(max_lag=100)
        
        assert 'autocorrelation' in autocorr
        assert 'lags' in autocorr
        assert len(autocorr['autocorrelation']) == 100
        assert autocorr['autocorrelation'][0] == 1.0  # Zero-lag should be 1

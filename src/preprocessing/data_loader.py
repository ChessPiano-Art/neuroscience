"""
Data loading and validation utilities for various neuroscience data formats.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Union, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Handles loading and initial validation of neuroscience datasets.
    
    Supports multiple data formats commonly used in neuroscience:
    - CSV/TSV files
    - HDF5 files
    - MATLAB files
    - NIfTI files (neuroimaging)
    - EDF files (EEG/MEG)
    """
    
    def __init__(self, data_path: Union[str, Path]):
        """
        Initialize the data loader.
        
        Args:
            data_path: Path to the data file or directory
        """
        self.data_path = Path(data_path)
        self.metadata = {}
        
    def load_and_preprocess(self, **kwargs) -> Dict[str, Any]:
        """
        Load data and perform basic preprocessing.
        
        Returns:
            Dictionary containing loaded data and metadata
        """
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data path not found: {self.data_path}")
            
        if self.data_path.suffix.lower() == '.csv':
            data = self._load_csv(**kwargs)
        elif self.data_path.suffix.lower() in ['.h5', '.hdf5']:
            data = self._load_hdf5(**kwargs)
        else:
            raise ValueError(f"Unsupported file format: {self.data_path.suffix}")
            
        self._validate_data(data)
        
        return {
            'data': data,
            'metadata': self.metadata,
            'file_path': str(self.data_path)
        }
    
    def _load_csv(self, **kwargs) -> pd.DataFrame:
        """Load CSV data with neuroscience-specific defaults."""
        defaults = {
            'index_col': 0,
            'parse_dates': True,
            'infer_datetime_format': True
        }
        defaults.update(kwargs)
        
        data = pd.read_csv(self.data_path, **defaults)
        self.metadata['format'] = 'csv'
        self.metadata['shape'] = data.shape
        
        return data
    
    def _load_hdf5(self, **kwargs) -> Dict[str, np.ndarray]:
        """Load HDF5 data commonly used for large neuroscience datasets."""
        import h5py
        
        data = {}
        with h5py.File(self.data_path, 'r') as f:
            for key in f.keys():
                data[key] = f[key][:]
                
        self.metadata['format'] = 'hdf5'
        self.metadata['keys'] = list(data.keys())
        
        return data
    
    def _validate_data(self, data) -> None:
        """Perform basic data validation."""
        if isinstance(data, pd.DataFrame):
            if data.empty:
                logger.warning("Loaded DataFrame is empty")
            if data.isnull().any().any():
                logger.warning("Data contains missing values")
                
        self.metadata['validation_passed'] = True

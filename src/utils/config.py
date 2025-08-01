"""
Configuration management utilities.
"""

import json
import yaml
from pathlib import Path
from typing import Dict, Any, Union


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load configuration from JSON or YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        if config_path.suffix.lower() == '.json':
            config = json.load(f)
        elif config_path.suffix.lower() in ['.yml', '.yaml']:
            config = yaml.safe_load(f)
        else:
            raise ValueError(f"Unsupported config format: {config_path.suffix}")
    
    return config


def save_config(config: Dict[str, Any], config_path: Union[str, Path]) -> None:
    """
    Save configuration to JSON or YAML file.
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration
    """
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        if config_path.suffix.lower() == '.json':
            json.dump(config, f, indent=2)
        elif config_path.suffix.lower() in ['.yml', '.yaml']:
            yaml.dump(config, f, default_flow_style=False)
        else:
            raise ValueError(f"Unsupported config format: {config_path.suffix}")


def get_default_config() -> Dict[str, Any]:
    """
    Get default configuration for neuroscience analysis.
    
    Returns:
        Default configuration dictionary
    """
    return {
        'preprocessing': {
            'sampling_rate': 1000.0,
            'filter_low': 0.5,
            'filter_high': 100.0,
            'notch_freq': 50.0
        },
        'analysis': {
            'frequency_bands': {
                'delta': [0.5, 4],
                'theta': [4, 8],
                'alpha': [8, 13],
                'beta': [13, 30],
                'gamma': [30, 100]
            },
            'psd_method': 'welch',
            'window_length': 1024
        },
        'visualization': {
            'figsize': [12, 8],
            'dpi': 100,
            'style': 'whitegrid'
        }
    }

"""
Input/output utilities for neuroscience data.
"""

import pickle
import json
import numpy as np
from pathlib import Path
from typing import Any, Dict, Union


def save_results(results: Dict[str, Any], output_path: Union[str, Path], 
                format: str = 'pickle') -> None:
    """
    Save analysis results to file.
    
    Args:
        results: Results dictionary to save
        output_path: Path to save results
        format: Output format ('pickle', 'json', 'npz')
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if format == 'pickle':
        with open(output_path, 'wb') as f:
            pickle.dump(results, f)
    elif format == 'json':
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=_json_serializer)
    elif format == 'npz':
        np.savez(output_path, **results)
    else:
        raise ValueError(f"Unsupported format: {format}")


def load_results(input_path: Union[str, Path], format: str = 'pickle') -> Dict[str, Any]:
    """
    Load analysis results from file.
    
    Args:
        input_path: Path to results file
        format: Input format ('pickle', 'json', 'npz')
        
    Returns:
        Results dictionary
    """
    input_path = Path(input_path)
    
    if not input_path.exists():
        raise FileNotFoundError(f"Results file not found: {input_path}")
    
    if format == 'pickle':
        with open(input_path, 'rb') as f:
            results = pickle.load(f)
    elif format == 'json':
        with open(input_path, 'r') as f:
            results = json.load(f)
    elif format == 'npz':
        results = dict(np.load(input_path))
    else:
        raise ValueError(f"Unsupported format: {format}")
    
    return results


def _json_serializer(obj):
    """JSON serializer for numpy arrays and other objects."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    else:
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

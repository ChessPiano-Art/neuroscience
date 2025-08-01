#!/usr/bin/env python3
"""
Example analysis script demonstrating the neuroscience package.

This script shows how to perform a complete analysis pipeline
from data generation to visualization.
"""

import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.utils.helpers import generate_synthetic_data
from src.analysis import SignalAnalyzer
from src.visualization import BrainPlotter
from src.utils.io_utils import save_results
from src.utils.config import get_default_config


def main():
    """Run example neuroscience analysis."""
    print("Starting neuroscience analysis example...")
    
    config = get_default_config()
    
    print("Generating synthetic data...")
    data, metadata = generate_synthetic_data(
        n_channels=config['preprocessing']['sampling_rate'] // 250,  # 4 channels
        n_samples=int(config['preprocessing']['sampling_rate'] * 5),  # 5 seconds
        sampling_rate=config['preprocessing']['sampling_rate'],
        noise_level=0.1
    )
    
    print(f"Generated data shape: {data.shape}")
    print(f"Duration: {metadata['duration']} seconds")
    
    print("Performing signal analysis...")
    analyzer = SignalAnalyzer(data, sampling_rate=metadata['sampling_rate'])
    results = analyzer.run_analysis()
    
    print("\nSignal Properties:")
    for prop, values in results['signal_properties'].items():
        if isinstance(values, np.ndarray):
            print(f"  {prop}: {values.mean():.3f} ± {values.std():.3f}")
        else:
            print(f"  {prop}: {values}")
    
    print("\nBand Power Analysis:")
    for band, power in results['band_power'].items():
        print(f"  {band.capitalize()}: {power.mean():.3f} ± {power.std():.3f}")
    
    print("\nGenerating visualizations...")
    plotter = BrainPlotter()
    
    plotter.plot_results(results, interactive=False)
    
    output_dir = Path(__file__).parent.parent / "results"
    output_dir.mkdir(exist_ok=True)
    
    results_file = output_dir / "example_analysis_results.pkl"
    save_results(results, results_file)
    print(f"Results saved to: {results_file}")
    
    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()

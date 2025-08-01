#!/usr/bin/env python3
"""
Generate sample neuroscience data for testing and examples.
"""

import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.utils.helpers import generate_synthetic_data


def main():
    """Generate and save sample data."""
    print("Generating sample neuroscience data...")
    
    data_dir = Path(__file__).parent.parent / "data" / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)
    
    
    print("Generating EEG-like data...")
    eeg_data, eeg_metadata = generate_synthetic_data(
        n_channels=32,
        n_samples=30000,  # 30 seconds at 1000 Hz
        sampling_rate=1000.0,
        noise_level=0.1
    )
    
    eeg_df = pd.DataFrame(
        eeg_data.T,
        columns=[f'EEG_{i+1:02d}' for i in range(eeg_data.shape[0])]
    )
    eeg_df.to_csv(data_dir / "sample_eeg_data.csv")
    
    print("Generating high-resolution single channel data...")
    single_data, single_metadata = generate_synthetic_data(
        n_channels=1,
        n_samples=100000,  # 100 seconds at 1000 Hz
        sampling_rate=1000.0,
        noise_level=0.05
    )
    
    single_df = pd.DataFrame(
        single_data.T,
        columns=['Neural_Signal']
    )
    single_df.to_csv(data_dir / "sample_single_channel.csv")
    
    print("Generating multi-trial data...")
    n_trials = 50
    trial_length = 2000  # 2 seconds per trial
    
    trial_data = []
    for trial in range(n_trials):
        trial_signals, _ = generate_synthetic_data(
            n_channels=8,
            n_samples=trial_length,
            sampling_rate=1000.0,
            noise_level=0.1 + 0.05 * np.random.randn()  # Variable noise
        )
        
        trial_df = pd.DataFrame(
            trial_signals.T,
            columns=[f'Ch_{i+1}' for i in range(trial_signals.shape[0])]
        )
        trial_df['trial'] = trial
        trial_df['time'] = np.arange(trial_length) / 1000.0
        trial_data.append(trial_df)
    
    multi_trial_df = pd.concat(trial_data, ignore_index=True)
    multi_trial_df.to_csv(data_dir / "sample_multi_trial.csv", index=False)
    
    print(f"Sample data saved to: {data_dir}")
    print("Generated files:")
    print("  - sample_eeg_data.csv (32 channels, 30 seconds)")
    print("  - sample_single_channel.csv (1 channel, 100 seconds)")
    print("  - sample_multi_trial.csv (8 channels, 50 trials)")


if __name__ == "__main__":
    main()

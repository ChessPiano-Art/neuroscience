"""
Signal plotting utilities for neuroscience data.
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import Optional, Tuple
import plotly.graph_objects as go


class SignalPlotter:
    """
    Signal plotting utilities for neuroscience data.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (12, 6)):
        """
        Initialize signal plotter.
        
        Args:
            figsize: Default figure size
        """
        self.figsize = figsize
    
    def plot_time_series(self, data: np.ndarray, sampling_rate: float = 1000.0,
                        title: str = "Neural Signal", interactive: bool = False) -> None:
        """
        Plot time series data.
        
        Args:
            data: Signal data
            sampling_rate: Sampling rate in Hz
            title: Plot title
            interactive: Whether to use interactive plotting
        """
        time = np.arange(len(data)) / sampling_rate
        
        if interactive:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=time, y=data, mode='lines', name='Signal'))
            fig.update_layout(
                title=title,
                xaxis_title='Time (s)',
                yaxis_title='Amplitude'
            )
            fig.show()
        else:
            plt.figure(figsize=self.figsize)
            plt.plot(time, data)
            plt.title(title)
            plt.xlabel('Time (s)')
            plt.ylabel('Amplitude')
            plt.grid(True)
            plt.show()
    
    def plot_multi_channel(self, data: np.ndarray, sampling_rate: float = 1000.0,
                          channel_names: Optional[list] = None) -> None:
        """
        Plot multi-channel data.
        
        Args:
            data: Multi-channel data (channels x time)
            sampling_rate: Sampling rate in Hz
            channel_names: Names of channels
        """
        n_channels = data.shape[0]
        time = np.arange(data.shape[1]) / sampling_rate
        
        fig, axes = plt.subplots(n_channels, 1, figsize=(self.figsize[0], 
                                                        self.figsize[1] * n_channels))
        if n_channels == 1:
            axes = [axes]
        
        for i, ax in enumerate(axes):
            ax.plot(time, data[i])
            if channel_names:
                ax.set_ylabel(channel_names[i])
            else:
                ax.set_ylabel(f'Channel {i+1}')
            ax.grid(True)
        
        axes[-1].set_xlabel('Time (s)')
        plt.tight_layout()
        plt.show()

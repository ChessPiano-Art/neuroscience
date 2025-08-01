"""
Brain visualization utilities for neuroscience data.
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, Any, Optional, Tuple
import plotly.graph_objects as go
import plotly.express as px


class BrainPlotter:
    """
    Comprehensive brain visualization tools.
    
    Provides methods for:
    - Signal plotting and visualization
    - Brain connectivity visualization
    - Statistical result visualization
    - Interactive plotting with Plotly
    """
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize the brain plotter.
        
        Args:
            figsize: Default figure size for matplotlib plots
        """
        self.figsize = figsize
        self.color_palette = px.colors.qualitative.Set3
        
    def plot_results(self, results: Dict[str, Any], 
                    interactive: bool = True) -> None:
        """
        Plot comprehensive analysis results.
        
        Args:
            results: Analysis results dictionary
            interactive: Whether to use interactive Plotly plots
        """
        if interactive:
            self._plot_interactive_results(results)
        else:
            self._plot_static_results(results)
    
    def _plot_interactive_results(self, results: Dict[str, Any]) -> None:
        """Create interactive plots using Plotly."""
        if 'psd' in results:
            self._plot_interactive_psd(results['psd'])
            
        if 'spectrogram' in results:
            self._plot_interactive_spectrogram(results['spectrogram'])
            
        if 'band_power' in results:
            self._plot_interactive_band_power(results['band_power'])
    
    def _plot_interactive_psd(self, psd_data: Dict[str, np.ndarray]) -> None:
        """Plot interactive power spectral density."""
        fig = go.Figure()
        
        freqs = psd_data['frequencies']
        power = psd_data['power']
        
        for i, channel_power in enumerate(power):
            fig.add_trace(go.Scatter(
                x=freqs,
                y=10 * np.log10(channel_power),
                mode='lines',
                name=f'Channel {i+1}',
                line=dict(color=self.color_palette[i % len(self.color_palette)])
            ))
        
        fig.update_layout(
            title='Power Spectral Density',
            xaxis_title='Frequency (Hz)',
            yaxis_title='Power (dB)',
            hovermode='x unified'
        )
        
        fig.show()
    
    def _plot_interactive_spectrogram(self, spec_data: Dict[str, np.ndarray]) -> None:
        """Plot interactive spectrogram."""
        fig = go.Figure(data=go.Heatmap(
            z=10 * np.log10(spec_data['spectrogram']),
            x=spec_data['times'],
            y=spec_data['frequencies'],
            colorscale='Viridis',
            colorbar=dict(title='Power (dB)')
        ))
        
        fig.update_layout(
            title='Time-Frequency Spectrogram',
            xaxis_title='Time (s)',
            yaxis_title='Frequency (Hz)'
        )
        
        fig.show()
    
    def _plot_interactive_band_power(self, band_data: Dict[str, np.ndarray]) -> None:
        """Plot interactive band power analysis."""
        bands = list(band_data.keys())
        n_channels = len(band_data[bands[0]])
        
        fig = go.Figure()
        
        for i in range(n_channels):
            powers = [band_data[band][i] for band in bands]
            fig.add_trace(go.Bar(
                x=bands,
                y=powers,
                name=f'Channel {i+1}',
                marker_color=self.color_palette[i % len(self.color_palette)]
            ))
        
        fig.update_layout(
            title='Band Power Analysis',
            xaxis_title='Frequency Band',
            yaxis_title='Power',
            barmode='group'
        )
        
        fig.show()
    
    def _plot_static_results(self, results: Dict[str, Any]) -> None:
        """Create static plots using Matplotlib."""
        n_plots = sum(1 for key in ['psd', 'spectrogram', 'band_power'] 
                     if key in results)
        
        if n_plots == 0:
            return
            
        fig, axes = plt.subplots(n_plots, 1, figsize=(self.figsize[0], 
                                                     self.figsize[1] * n_plots))
        if n_plots == 1:
            axes = [axes]
            
        plot_idx = 0
        
        if 'psd' in results:
            self._plot_static_psd(results['psd'], axes[plot_idx])
            plot_idx += 1
            
        if 'spectrogram' in results:
            self._plot_static_spectrogram(results['spectrogram'], axes[plot_idx])
            plot_idx += 1
            
        if 'band_power' in results:
            self._plot_static_band_power(results['band_power'], axes[plot_idx])
            plot_idx += 1
        
        plt.tight_layout()
        plt.show()
    
    def _plot_static_psd(self, psd_data: Dict[str, np.ndarray], ax) -> None:
        """Plot static power spectral density."""
        freqs = psd_data['frequencies']
        power = psd_data['power']
        
        for i, channel_power in enumerate(power):
            ax.semilogy(freqs, channel_power, label=f'Channel {i+1}')
            
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('Power')
        ax.set_title('Power Spectral Density')
        ax.legend()
        ax.grid(True)
    
    def _plot_static_spectrogram(self, spec_data: Dict[str, np.ndarray], ax) -> None:
        """Plot static spectrogram."""
        im = ax.pcolormesh(
            spec_data['times'], 
            spec_data['frequencies'],
            10 * np.log10(spec_data['spectrogram']),
            shading='gouraud'
        )
        
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Frequency (Hz)')
        ax.set_title('Time-Frequency Spectrogram')
        plt.colorbar(im, ax=ax, label='Power (dB)')
    
    def _plot_static_band_power(self, band_data: Dict[str, np.ndarray], ax) -> None:
        """Plot static band power analysis."""
        bands = list(band_data.keys())
        n_channels = len(band_data[bands[0]])
        
        x = np.arange(len(bands))
        width = 0.8 / n_channels
        
        for i in range(n_channels):
            powers = [band_data[band][i] for band in bands]
            ax.bar(x + i * width, powers, width, label=f'Channel {i+1}')
            
        ax.set_xlabel('Frequency Band')
        ax.set_ylabel('Power')
        ax.set_title('Band Power Analysis')
        ax.set_xticks(x + width * (n_channels - 1) / 2)
        ax.set_xticklabels(bands)
        ax.legend()

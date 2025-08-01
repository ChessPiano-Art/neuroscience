"""
Computational neuroscience models.
"""

import numpy as np
from typing import Dict, Tuple


class ComputationalModel:
    """
    Computational models for neuroscience simulations.
    """
    
    def __init__(self, model_type: str = 'leaky_integrate_fire'):
        """
        Initialize computational model.
        
        Args:
            model_type: Type of computational model
        """
        self.model_type = model_type
        self.parameters = self._get_default_parameters()
    
    def _get_default_parameters(self) -> Dict[str, float]:
        """Get default parameters for the model."""
        if self.model_type == 'leaky_integrate_fire':
            return {
                'tau_m': 20.0,  # membrane time constant (ms)
                'v_rest': -70.0,  # resting potential (mV)
                'v_threshold': -50.0,  # spike threshold (mV)
                'v_reset': -80.0,  # reset potential (mV)
                'r_m': 10.0  # membrane resistance (MOhm)
            }
        else:
            return {}
    
    def simulate(self, current: np.ndarray, dt: float = 0.1, 
                duration: float = 1000.0) -> Dict[str, np.ndarray]:
        """
        Simulate the computational model.
        
        Args:
            current: Input current (nA)
            dt: Time step (ms)
            duration: Simulation duration (ms)
            
        Returns:
            Simulation results
        """
        if self.model_type == 'leaky_integrate_fire':
            return self._simulate_lif(current, dt, duration)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def _simulate_lif(self, current: np.ndarray, dt: float, 
                     duration: float) -> Dict[str, np.ndarray]:
        """Simulate leaky integrate-and-fire neuron."""
        n_steps = int(duration / dt)
        time = np.arange(n_steps) * dt
        
        voltage = np.zeros(n_steps)
        spikes = np.zeros(n_steps, dtype=bool)
        
        v = self.parameters['v_rest']
        
        for i in range(n_steps):
            if i < len(current):
                I = current[i]
            else:
                I = 0.0
            
            dv = (-(v - self.parameters['v_rest']) + 
                  self.parameters['r_m'] * I) / self.parameters['tau_m']
            v += dv * dt
            
            if v >= self.parameters['v_threshold']:
                spikes[i] = True
                v = self.parameters['v_reset']
            
            voltage[i] = v
        
        return {
            'time': time,
            'voltage': voltage,
            'spikes': spikes,
            'spike_times': time[spikes]
        }

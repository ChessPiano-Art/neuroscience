# Getting Started with the Neuroscience Package

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Install from Source
```bash
git clone https://github.com/ChessPiano-Art/neuroscience.git
cd neuroscience
pip install -e .
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Generate Sample Data
```python
from src.utils.helpers import generate_synthetic_data

# Generate synthetic neural data
data, metadata = generate_synthetic_data(
    n_channels=8,
    n_samples=5000,
    sampling_rate=1000.0,
    noise_level=0.1
)

print(f"Data shape: {data.shape}")
print(f"Duration: {metadata['duration']} seconds")
```

### 2. Basic Signal Analysis
```python
from src.analysis import SignalAnalyzer

# Create analyzer
analyzer = SignalAnalyzer(data, sampling_rate=1000.0)

# Run comprehensive analysis
results = analyzer.run_analysis()

# View results
print("Signal Properties:")
for prop, values in results['signal_properties'].items():
    print(f"  {prop}: {values}")
```

### 3. Visualization
```python
from src.visualization import BrainPlotter

# Create plotter
plotter = BrainPlotter()

# Plot analysis results
plotter.plot_results(results, interactive=True)
```

### 4. Data Preprocessing
```python
from src.preprocessing import SignalProcessor

# Create processor
processor = SignalProcessor(sampling_rate=1000.0)

# Apply filters
filtered_data = processor.bandpass_filter(data, 8, 30)  # Beta band
clean_data = processor.notch_filter(filtered_data, 50)  # Remove line noise
```

## Example Workflows

### Complete Analysis Pipeline
```python
import numpy as np
from src.utils.helpers import generate_synthetic_data
from src.preprocessing import SignalProcessor, QualityController
from src.analysis import SignalAnalyzer, ConnectivityAnalyzer
from src.visualization import BrainPlotter
from src.utils.io_utils import save_results

# 1. Generate or load data
data, metadata = generate_synthetic_data(n_channels=16, n_samples=10000)

# 2. Quality control
qc = QualityController()
quality_metrics = qc.assess_signal_quality(data[0])
print(f"Signal quality: {quality_metrics}")

# 3. Preprocessing
processor = SignalProcessor(sampling_rate=metadata['sampling_rate'])
filtered_data = processor.bandpass_filter(data, 1, 100)

# 4. Analysis
analyzer = SignalAnalyzer(filtered_data, sampling_rate=metadata['sampling_rate'])
results = analyzer.run_analysis()

# 5. Connectivity analysis
connectivity = ConnectivityAnalyzer(filtered_data, sampling_rate=metadata['sampling_rate'])
correlation_matrix = connectivity.compute_correlation()

# 6. Visualization
plotter = BrainPlotter()
plotter.plot_results(results)

# 7. Save results
save_results({
    'analysis': results,
    'connectivity': correlation_matrix,
    'metadata': metadata
}, 'analysis_results.pkl')
```

## Configuration

### Using Configuration Files
```python
from src.utils.config import load_config

# Load configuration
config = load_config('configs/analysis_config.yaml')

# Use in analysis
analyzer = SignalAnalyzer(
    data, 
    sampling_rate=config['preprocessing']['sampling_rate']
)
```

### Custom Configuration
```python
from src.utils.config import get_default_config, save_config

# Get default configuration
config = get_default_config()

# Modify settings
config['analysis']['frequency_bands']['custom'] = [15, 25]

# Save custom configuration
save_config(config, 'my_config.yaml')
```

## Working with Real Data

### Loading CSV Data
```python
from src.preprocessing import DataLoader

# Load CSV file
loader = DataLoader('path/to/your/data.csv')
result = loader.load_and_preprocess()

data = result['data']
metadata = result['metadata']
```

### Loading HDF5 Data
```python
# For HDF5 files
loader = DataLoader('path/to/your/data.h5')
result = loader.load_and_preprocess()
```

## Advanced Features

### Machine Learning Pipeline
```python
from src.modeling import MLPipeline
from src.preprocessing import FeatureExtractor

# Extract features
extractor = FeatureExtractor()
features = []
labels = []

for i, sample in enumerate(data_samples):
    feature_vector = extractor.extract_statistical_features(sample)
    features.append(list(feature_vector.values()))
    labels.append(sample_labels[i])

# Train ML model
ml_pipeline = MLPipeline(task_type='classification')
results = ml_pipeline.train_and_evaluate(np.array(features), np.array(labels))

print(f"Test accuracy: {results['test_score']:.3f}")
```

### Computational Modeling
```python
from src.modeling import ComputationalModel

# Create LIF neuron model
model = ComputationalModel('leaky_integrate_fire')

# Define input current
current = np.zeros(1000)
current[200:800] = 1.5  # Step current

# Run simulation
results = model.simulate(current, dt=0.1, duration=100.0)

# Plot results
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
plt.subplot(2, 1, 1)
plt.plot(results['time'], current)
plt.ylabel('Current (nA)')

plt.subplot(2, 1, 2)
plt.plot(results['time'], results['voltage'])
plt.ylabel('Voltage (mV)')
plt.xlabel('Time (ms)')
plt.show()
```

## Jupyter Notebooks

The package includes example notebooks in the `notebooks/` directory:

1. **01_exploratory_analysis.ipynb**: Basic data exploration and visualization
2. **02_signal_analysis.ipynb**: Advanced signal analysis techniques
3. **03_modeling_example.ipynb**: Machine learning and computational modeling

To run the notebooks:
```bash
jupyter notebook notebooks/
```

## Command Line Scripts

### Generate Sample Data
```bash
python scripts/generate_sample_data.py
```

### Run Example Analysis
```bash
python scripts/example_analysis.py
```

## Testing

Run the test suite to verify installation:
```bash
pytest tests/
```

Run specific test modules:
```bash
pytest tests/test_preprocessing.py
pytest tests/test_analysis.py
```

## Common Issues and Solutions

### Import Errors
If you encounter import errors, make sure you've installed the package in development mode:
```bash
pip install -e .
```

### Missing Dependencies
Install all required dependencies:
```bash
pip install -r requirements.txt
```

### Memory Issues with Large Data
For large datasets, consider:
- Processing data in chunks
- Using the `data/processed/` directory for intermediate results
- Reducing sampling rate if appropriate

### Visualization Issues
If plots don't display:
- For Jupyter notebooks, use `%matplotlib inline`
- For interactive plots, ensure you have a display backend
- Try switching between interactive and static plotting modes

## Getting Help

1. Check the documentation in the `docs/` directory
2. Look at example notebooks for usage patterns
3. Review the test files for expected behavior
4. Check the GitHub issues for known problems

## Next Steps

1. Explore the example notebooks
2. Try the package with your own data
3. Read the architecture documentation for deeper understanding
4. Consider contributing new features or improvements

Happy analyzing!

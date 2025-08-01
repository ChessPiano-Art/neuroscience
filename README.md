# Neuroscience Analysis Project

This project contains tools for analyzing brain data and neural patterns.

## Features

- Brain data loading and preprocessing
- Neural network implementation
- Data visualization
- Statistical analysis

## Files

- `brain_analyzer.py` - Main brain analysis class
- `neural_network.py` - Neural network implementation
- `data_utils.py` - Utility functions for data processing

## Usage

```python
from brain_analyzer import BrainAnalyzer

analyzer = BrainAnalyzer('your_data.csv')
analyzer.load_data()
analyzer.preprocess_data()
results = analyzer.analyze_brain_patterns()
analyzer.visualize_results()
```

## Requirements

- numpy
- pandas
- matplotlib
- scikit-learn
- torch
- seaborn

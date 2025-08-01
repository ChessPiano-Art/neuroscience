import pandas as pd
import numpy as np
from typing import List, Dict, Any

def load_brain_data(file_path: str) -> pd.DataFrame:
    """
    Load brain data from CSV file
    
    Args:
        file_path: Path to the CSV file containing brain data
        
    Returns:
        DataFrame containing the loaded brain data
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        pd.errors.EmptyDataError: If the file is empty
    """
    try:
        data = pd.read_csv(file_path)
        return data
    except FileNotFoundError:
        print(f"File {file_path} not found!")
        raise
    except pd.errors.EmptyDataError:
        print(f"File {file_path} is empty!")
        raise

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the brain data by removing outliers and missing values"""
    cleaned_df = df.dropna()
    
    numeric_columns = cleaned_df.select_dtypes(include=[np.number]).columns
    
    for col in numeric_columns:
        Q1 = cleaned_df[col].quantile(0.25)
        Q3 = cleaned_df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        cleaned_df = cleaned_df[(cleaned_df[col] >= lower_bound) & (cleaned_df[col] <= upper_bound)]
    
    return cleaned_df

def calculate_brain_metrics(data: pd.DataFrame) -> Dict[str, float]:
    """Calculate various brain-related metrics"""
    metrics = {}
    
    numeric_data = data.select_dtypes(include=[np.number])
    
    metrics['mean_activity'] = numeric_data.mean().mean()
    metrics['std_activity'] = numeric_data.std().mean()
    metrics['max_activity'] = numeric_data.max().max()
    metrics['min_activity'] = numeric_data.min().min()
    
    return metrics

class BrainDataProcessor:
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.raw_data = None
        self.processed_data = None
        
    def load_and_process(self):
        """Load and process brain data"""
        self.raw_data = load_brain_data(self.data_path)
        self.processed_data = clean_data(self.raw_data)
        return self.processed_data
        
    def get_summary_stats(self):
        """Get summary statistics of the processed data"""
        if self.processed_data is None:
            raise ValueError("Data not processed yet!")
            
        return self.processed_data.describe()

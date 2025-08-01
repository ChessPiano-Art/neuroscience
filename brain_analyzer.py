import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import seaborn as sns


class BrainAnalyzer:
    def __init__(self, data_path):
        self.data_path = data_path
        self.brain_data = None
        self.processed_data = None
        self.results = {}
        
    def load_data(self):
        try:
            self.brain_data = pd.read_csv(self.data_path)
            print("Data loaded successfully!")
            return True
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def preprocess_data(self):
        if self.brain_data is None:
            print("No data loaded!")
            return False
            
        self.processed_data = self.brain_data.dropna()
        
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        numeric_cols = self.processed_data.select_dtypes(include=[np.number]).columns
        self.processed_data[numeric_cols] = scaler.fit_transform(self.processed_data[numeric_cols])
        
        return True
    
    def analyze_brain_patterns(self):
        if self.processed_data is None:
            print("Data not preprocessed!")
            return None
            
        pca = PCA(n_components=3)
        pca_result = pca.fit_transform(self.processed_data.select_dtypes(include=[np.number]))
        
        self.results['pca_components'] = pca.components_
        self.results['explained_variance'] = pca.explained_variance_ratio_
        
        return pca_result
    
    def visualize_results(self):
        if not self.results:
            print("No results to visualize!")
            return
            
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 2, 1)
        plt.bar(range(len(self.results['explained_variance'])), self.results['explained_variance'])
        plt.title('PCA Explained Variance')
        plt.xlabel('Component')
        plt.ylabel('Variance Explained')
        
        plt.subplot(2, 2, 2)
        if self.processed_data is not None:
            self.processed_data.hist(bins=20, ax=plt.gca())
        plt.title('Data Distribution')
        
        plt.tight_layout()
        plt.savefig('brain_analysis_results.png')
        plt.show()

def main():
    analyzer = BrainAnalyzer('brain_data.csv')
    
    if analyzer.load_data():
        if analyzer.preprocess_data():
            results = analyzer.analyze_brain_patterns()
            if results is not None:
                analyzer.visualize_results()
                print("Brain analysis completed successfully!")
            else:
                print("Analysis failed!")
        else:
            print("Preprocessing failed!")
    else:
        print("Data loading failed!")

if __name__ == "__main__":
    main()

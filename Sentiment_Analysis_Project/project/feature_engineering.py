"""
Feature Engineering Module
===========================
This module handles conversion of text data into numerical features using:
- TF-IDF (Term Frequency-Inverse Document Frequency)
- Count Vectorizer
- Word embeddings concepts
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
import pickle
import os


class FeatureEngineer:
    """
    Class for converting text into numerical features.
    
    Methods:
    --------
    fit_tfidf(texts, max_features=5000, ngram_range=(1,2))
        Fit TF-IDF vectorizer on texts
    transform_tfidf(texts)
        Transform texts using fitted TF-IDF vectorizer
    fit_count_vectorizer(texts, max_features=5000, ngram_range=(1,1))
        Fit CountVectorizer on texts
    transform_count_vectorizer(texts)
        Transform texts using fitted CountVectorizer
    fit_and_transform_tfidf(texts, max_features=5000)
        Fit and transform texts using TF-IDF
    fit_and_transform_count_vectorizer(texts, max_features=5000)
        Fit and transform texts using CountVectorizer
    save_vectorizer(vectorizer, filepath)
        Save vectorizer to disk
    load_vectorizer(filepath)
        Load vectorizer from disk
    get_feature_names(vectorizer)
        Get feature names from vectorizer
    """
    
    def __init__(self):
        """Initialize feature engineer."""
        self.tfidf_vectorizer = None
        self.count_vectorizer = None
    
    def fit_tfidf(self, texts, max_features=5000, ngram_range=(1, 2), 
                   min_df=2, max_df=0.8):
        """
        Fit TF-IDF vectorizer on texts.
        
        Parameters:
        -----------
        texts : list or pd.Series
            Input texts
        max_features : int
            Maximum number of features to extract
        ngram_range : tuple
            N-gram range (e.g., (1,2) for unigrams and bigrams)
        min_df : int or float
            Minimum document frequency
        max_df : float
            Maximum document frequency as proportion
        
        Returns:
        --------
        self
        """
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            lowercase=True,
            stop_words='english'
        )
        self.tfidf_vectorizer.fit(texts)
        return self
    
    def transform_tfidf(self, texts):
        """
        Transform texts using fitted TF-IDF vectorizer.
        
        Parameters:
        -----------
        texts : list or pd.Series
            Input texts
        
        Returns:
        --------
        sparse matrix
            TF-IDF features
        """
        if self.tfidf_vectorizer is None:
            raise ValueError("TF-IDF vectorizer not fitted. Call fit_tfidf() first.")
        return self.tfidf_vectorizer.transform(texts)
    
    def fit_count_vectorizer(self, texts, max_features=5000, ngram_range=(1, 1),
                            min_df=2, max_df=0.8):
        """
        Fit CountVectorizer on texts.
        
        Parameters:
        -----------
        texts : list or pd.Series
            Input texts
        max_features : int
            Maximum number of features to extract
        ngram_range : tuple
            N-gram range
        min_df : int or float
            Minimum document frequency
        max_df : float
            Maximum document frequency as proportion
        
        Returns:
        --------
        self
        """
        self.count_vectorizer = CountVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            lowercase=True,
            stop_words='english'
        )
        self.count_vectorizer.fit(texts)
        return self
    
    def transform_count_vectorizer(self, texts):
        """
        Transform texts using fitted CountVectorizer.
        
        Parameters:
        -----------
        texts : list or pd.Series
            Input texts
        
        Returns:
        --------
        sparse matrix
            Count features
        """
        if self.count_vectorizer is None:
            raise ValueError("CountVectorizer not fitted. Call fit_count_vectorizer() first.")
        return self.count_vectorizer.transform(texts)
    
    def fit_and_transform_tfidf(self, texts, max_features=5000, ngram_range=(1, 2)):
        """Fit and transform texts using TF-IDF."""
        self.fit_tfidf(texts, max_features=max_features, ngram_range=ngram_range)
        return self.transform_tfidf(texts)
    
    def fit_and_transform_count_vectorizer(self, texts, max_features=5000, ngram_range=(1, 1)):
        """Fit and transform texts using CountVectorizer."""
        self.fit_count_vectorizer(texts, max_features=max_features, ngram_range=ngram_range)
        return self.transform_count_vectorizer(texts)
    
    @staticmethod
    def save_vectorizer(vectorizer, filepath):
        """Save vectorizer to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(vectorizer, f)
        print(f"Vectorizer saved to {filepath}")
    
    @staticmethod
    def load_vectorizer(filepath):
        """Load vectorizer from disk."""
        with open(filepath, 'rb') as f:
            vectorizer = pickle.load(f)
        print(f"Vectorizer loaded from {filepath}")
        return vectorizer
    
    @staticmethod
    def get_feature_names(vectorizer):
        """Get feature names from vectorizer."""
        if hasattr(vectorizer, 'get_feature_names_out'):
            return vectorizer.get_feature_names_out()
        else:
            return vectorizer.get_feature_names()
    
    def get_top_features(self, vectorizer, top_n=20):
        """Get top N features by importance."""
        feature_names = self.get_feature_names(vectorizer)
        return feature_names[:top_n]


def compare_vectorizers(texts, sample_size=3):
    """
    Compare TF-IDF and CountVectorizer outputs.
    
    Parameters:
    -----------
    texts : list or pd.Series
        Input texts
    sample_size : int
        Number of samples to display
    """
    engineer = FeatureEngineer()
    
    print("\n" + "="*80)
    print("FEATURE ENGINEERING COMPARISON: TF-IDF vs CountVectorizer")
    print("="*80 + "\n")
    
    # TF-IDF
    print("TF-IDF Vectorizer:")
    print("-" * 80)
    tfidf_features = engineer.fit_and_transform_tfidf(texts, max_features=100)
    print(f"Shape: {tfidf_features.shape}")
    print(f"Sparsity: {1.0 - tfidf_features.nnz / (tfidf_features.shape[0] * tfidf_features.shape[1]):.2%}")
    print(f"Top features: {engineer.get_top_features(engineer.tfidf_vectorizer, top_n=10)}\n")
    
    # CountVectorizer
    print("CountVectorizer:")
    print("-" * 80)
    count_features = engineer.fit_and_transform_count_vectorizer(texts, max_features=100)
    print(f"Shape: {count_features.shape}")
    print(f"Sparsity: {1.0 - count_features.nnz / (count_features.shape[0] * count_features.shape[1]):.2%}")
    print(f"Top features: {engineer.get_top_features(engineer.count_vectorizer, top_n=10)}\n")


if __name__ == "__main__":
    # Example usage
    sample_texts = [
        "This product is amazing and I love it",
        "Terrible experience, very disappointed",
        "Good quality but expensive",
        "Excellent service and fast delivery",
        "Not worth the price, poor quality"
    ]
    
    compare_vectorizers(sample_texts)

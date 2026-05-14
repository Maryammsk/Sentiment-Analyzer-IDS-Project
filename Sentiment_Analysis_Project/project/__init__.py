"""
Sentiment Analysis Project Package
===================================

Main package for sentiment classification using machine learning.

Modules:
--------
- model: SentimentModel class for training and prediction
- preprocessing: Text preprocessing utilities
- dataset: Dataset handling and management
- feature_engineering: Feature engineering for TF-IDF
- evaluation: Model evaluation metrics and visualizations
- train: Training pipeline

Author: Sentiment Analysis Team
Version: 2.0
Date: 2026
"""

from .model import SentimentModel
from .preprocessing import preprocess_text, preprocess_dataframe

__all__ = [
    'SentimentModel',
    'preprocess_text',
    'preprocess_dataframe',
]

__version__ = '2.0'

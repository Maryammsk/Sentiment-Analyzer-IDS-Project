"""
Model Training and Evaluation Module
====================================

This module handles training and evaluation of multiple machine learning models
for sentiment analysis classification.

Supported Models:
-----------------
1. Logistic Regression (Default - Best Performance)
2. Naive Bayes (Fast, Probabilistic)
3. Linear Support Vector Machine (SVM)

Author: Sentiment Analysis Team
Date: 2026
Version: 2.0

Key Classes:
-----------
SentimentModel
    Wrapper class for individual sentiment classification models
    
ModelComparator
    Class for comparing and evaluating multiple models

Dependencies:
-----------
- scikit-learn (LogisticRegression, MultinomialNB, LinearSVC, TfidfVectorizer)
- pandas, numpy
- pickle for model persistence

Example Usage:
-----------
    from model import SentimentModel, ModelComparator
    
    # Single model training
    model = SentimentModel('logistic')
    model.train(X_train, y_train)
    scores = model.evaluate(X_test, y_test)
    
    # Multi-model comparison
    comparator = ModelComparator()
    comparator.train_all_models(X_train, y_train)
    comparator.evaluate_all_models(X_test, y_test)
    comparator.compare_models()
"""

import pickle
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings
import os

warnings.filterwarnings('ignore')


class SentimentModel:
    """
    Sentiment analysis model wrapper for classification tasks.
    
    Provides unified interface for multiple model types with consistent API
    for training, prediction, and evaluation.
    
    Supported Models:
    - logistic: Logistic Regression (best accuracy, good generalization)
    - naive_bayes: Multinomial Naive Bayes (fast, probabilistic)
    - svm: Linear Support Vector Machine (good for high-dimensional data)
    
    Attributes:
    -----------
    model_type : str
        Type of model ('logistic', 'naive_bayes', 'svm')
    model_name : str
        Full name of the model for display
    model : sklearn estimator
        Underlying sklearn model instance
    vectorizer : TfidfVectorizer
        Text feature vectorizer with TF-IDF transformation
    scores : dict
        Performance metrics from last evaluation
    
    Methods:
    --------
    train(X_train_text, y_train)
        Train model on text data and labels
    predict(X_text)
        Predict sentiment labels
    predict_proba(X_text)
        Get prediction probabilities (if supported)
    evaluate(X_test_text, y_test)
        Evaluate model performance on test data
    save(filepath)
        Save model to disk
    load(filepath) - static
        Load model from disk
    """
    
    def __init__(self, model_type='logistic', max_features=5000, ngram_range=(1, 2)):
        """
        Initialize sentiment model.
        
        Parameters:
        -----------
        model_type : str
            Type of model to initialize.
            Options: 'logistic' (default), 'naive_bayes', 'svm'
        max_features : int
            Maximum number of features for TF-IDF vectorizer.
            Default: 5000 (limits vocabulary size)
        ngram_range : tuple
            N-gram range for TF-IDF tokenization.
            Default: (1,2) includes unigrams and bigrams
        
        Raises:
        ------
        ValueError
            If model_type is not recognized
        
        Example:
        -------
        >>> model = SentimentModel('logistic')
        >>> model = SentimentModel('svm', max_features=3000)
        """
        
        self.model_type = model_type
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            lowercase=True,
            stop_words='english',
            min_df=2,
            max_df=0.8,
            sublinear_tf=True
        )
        self.scores = {}
        
        # Initialize model based on type with tuned hyperparameters
        if model_type == 'logistic':
            self.model = LogisticRegression(
                max_iter=1000,
                random_state=42,
                solver='lbfgs',
                class_weight='balanced'
            )
            self.model_name = 'Logistic Regression'
        
        elif model_type == 'naive_bayes':
            self.model = MultinomialNB(alpha=1.0)
            self.model_name = 'Naive Bayes (Multinomial)'
        
        elif model_type == 'svm':
            self.model = LinearSVC(
                max_iter=2000,
                random_state=42,
                loss='squared_hinge',
                class_weight='balanced'
            )
            self.model_name = 'Linear SVM'
        
        else:
            raise ValueError(
                f"Unknown model type: {model_type}. "
                "Choose from: 'logistic', 'naive_bayes', 'svm'"
            )
    
    def train(self, X_train_text, y_train):
        """
        Train model on text data.
        
        Fits the TF-IDF vectorizer on training text and trains the classification
        model. Handles text preprocessing, feature extraction, and model fitting.
        
        Parameters:
        -----------
        X_train_text : list or pd.Series
            Training text samples
        y_train : array-like
            Training labels (sentiment values: -1, 0, 1)
            
        Returns:
        --------
        self
            Returns self for method chaining
        
        Raises:
        ------
        ValueError
            If X_train_text and y_train have different lengths
        
        Example:
        -------
        >>> model = SentimentModel('logistic')
        >>> model.train(df['text'], df['sentiment'])
        >>> # Now ready for prediction
        """
        
        print(f"\n🔧 Training {self.model_name}...")
        
        # Validate input
        if len(X_train_text) != len(y_train):
            raise ValueError("X_train_text and y_train must have same length")
        
        # Fit vectorizer and transform training data
        X_train_tfidf = self.vectorizer.fit_transform(X_train_text)
        
        print(f"  Features extracted: {X_train_tfidf.shape[1]}")
        print(f"  Training samples: {X_train_tfidf.shape[0]}")
        print(f"  Sparsity: {1.0 - X_train_tfidf.nnz / (X_train_tfidf.shape[0] * X_train_tfidf.shape[1]):.2%}")
        
        # Train model
        self.model.fit(X_train_tfidf, y_train)
        
        print(f"✓ {self.model_name} trained successfully!")
        
        return self
    
    def predict(self, X_text):
        """
        Predict sentiment labels for text data.
        
        Transforms text to features using the vectorizer and predicts labels
        using the trained model.
        
        Parameters:
        -----------
        X_text : list or pd.Series
            Text samples to predict
            
        Returns:
        --------
        array-like
            Predicted sentiment labels (-1 for negative, 0 for neutral, 1 for positive)
        
        Raises:
        ------
        RuntimeError
            If model hasn't been trained yet
        
        Example:
        -------
        >>> model = SentimentModel('logistic')
        >>> model.train(X_train, y_train)
        >>> predictions = model.predict(["Great product!", "Not satisfied"])
        >>> # Returns: array([ 1, -1])
        """
        
        X_tfidf = self.vectorizer.transform(X_text)
        return self.model.predict(X_tfidf)
    
    def predict_proba(self, X_text):
        """
        Get prediction probabilities for text data.
        
        Returns probability estimates for each class. Only available for models
        that support probabilistic predictions (Logistic Regression, Naive Bayes).
        
        Parameters:
        -----------
        X_text : list or pd.Series
            Text samples to predict
            
        Returns:
        --------
        array-like or None
            Predicted probability for each class, or None if model doesn't support
            probabilities (e.g., SVM without probability calibration)
        
        Example:
        -------
        >>> model = SentimentModel('naive_bayes')
        >>> model.train(X_train, y_train)
        >>> proba = model.predict_proba(["Good product"])
        >>> # Returns: [[0.1, 0.2, 0.7]] indicating 70% positive confidence
        """
        
        X_tfidf = self.vectorizer.transform(X_text)
        
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X_tfidf)
        else:
            return None
    
    def evaluate(self, X_test_text, y_test):
        """
        Evaluate model performance on test data.
        
        Calculates comprehensive performance metrics including accuracy, precision,
        recall, F1-score, and confusion matrix using weighted averages for
        multi-class classification.
        
        Parameters:
        -----------
        X_test_text : list or pd.Series
            Test text samples
        y_test : array-like
            Test labels
            
        Returns:
        --------
        dict
            Dictionary with performance metrics:
            - 'accuracy': Overall accuracy (correct / total)
            - 'precision': Weighted precision across classes
            - 'recall': Weighted recall across classes
            - 'f1': Weighted F1-score across classes
            - 'confusion_matrix': Confusion matrix array
            - 'predictions': Predicted labels
        
        Example:
        -------
        >>> model = SentimentModel('logistic')
        >>> model.train(X_train, y_train)
        >>> metrics = model.evaluate(X_test, y_test)
        >>> print(f"Accuracy: {metrics['accuracy']:.4f}")
        """
        
        # Get predictions
        y_pred = self.predict(X_test_text)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        # Store scores
        self.scores = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm,
            'predictions': y_pred
        }
        
        # Print results
        print(f"\n📊 {self.model_name} Performance:")
        print(f"  ✓ Accuracy:  {accuracy:.4f}")
        print(f"  ✓ Precision: {precision:.4f}")
        print(f"  ✓ Recall:    {recall:.4f}")
        print(f"  ✓ F1-Score:  {f1:.4f}")
        
        return self.scores
    
    def save(self, filepath):
        """
        Save trained model to disk.
        
        Saves the complete model object (including vectorizer) using pickle.
        Creates directory if it doesn't exist.
        
        Parameters:
        -----------
        filepath : str
            Path to save the model file
        
        Example:
        -------
        >>> model = SentimentModel('logistic')
        >>> model.train(X_train, y_train)
        >>> model.save('models/sentiment_model.pkl')
        """
        
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        
        print(f"✓ Model saved: {filepath}")
    
    @staticmethod
    def load(filepath):
        """
        Load trained model from disk.
        
        Loads a previously saved model object from disk. The loaded model can be
        used immediately for prediction.
        
        Parameters:
        -----------
        filepath : str
            Path to the saved model file
            
        Returns:
        --------
        SentimentModel
            Loaded model instance ready for prediction
        
        Raises:
        ------
        FileNotFoundError
            If model file doesn't exist
        
        Example:
        -------
        >>> model = SentimentModel.load('models/sentiment_model.pkl')
        >>> predictions = model.predict(["This is great!"])
        """
        
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        
        print(f"✓ Model loaded: {filepath}")
        return model


class ModelComparator:
    """
    Class for training and comparing multiple sentiment models.
    
    Trains all available model types, evaluates them on the same test set,
    and provides detailed comparison metrics and analysis.
    
    Attributes:
    -----------
    models : dict
        Dictionary of SentimentModel instances keyed by model type
    results : dict
        Dictionary of evaluation results for each model
    
    Methods:
    --------
    train_all_models(X_train, y_train)
        Train all model types on the same training data
    evaluate_all_models(X_test, y_test)
        Evaluate all trained models on the same test data
    get_best_model()
        Return best performing model based on F1-score
    compare_models()
        Print detailed comparison table of all models
    get_comparison_df()
        Return comparison results as pandas DataFrame
    save_best_model(filepath)
        Save best performing model to disk
    """
    
    def __init__(self):
        """
        Initialize ModelComparator with all three model types.
        
        Creates instances of Logistic Regression, Naive Bayes, and Linear SVM
        with default hyperparameters.
        
        Example:
        -------
        >>> comparator = ModelComparator()
        >>> comparator.train_all_models(X_train, y_train)
        >>> comparator.evaluate_all_models(X_test, y_test)
        """
        
        self.models = {
            'logistic': SentimentModel('logistic'),
            'naive_bayes': SentimentModel('naive_bayes'),
            'svm': SentimentModel('svm')
        }
        self.results = {}
    
    def train_all_models(self, X_train_text, y_train):
        """
        Train all model types on the same training data.
        
        Sequentially trains Logistic Regression, Naive Bayes, and Linear SVM
        on identical training data to ensure fair comparison.
        
        Parameters:
        -----------
        X_train_text : list or pd.Series
            Training text samples
        y_train : array-like
            Training labels (sentiment values: -1, 0, 1)
        
        Example:
        -------
        >>> comparator = ModelComparator()
        >>> comparator.train_all_models(df['text'], df['sentiment'])
        """
        
        print("\n" + "="*80)
        print("🚀 TRAINING ALL MODELS")
        print("="*80)
        
        for name, model in self.models.items():
            model.train(X_train_text, y_train)
    
    def evaluate_all_models(self, X_test_text, y_test):
        """
        Evaluate all trained models on the same test data.
        
        Evaluates each trained model on identical test data, capturing performance
        metrics for comparison.
        
        Parameters:
        -----------
        X_test_text : list or pd.Series
            Test text samples
        y_test : array-like
            Test labels
        
        Example:
        -------
        >>> comparator = ModelComparator()
        >>> comparator.train_all_models(X_train, y_train)
        >>> comparator.evaluate_all_models(X_test, y_test)
        """
        
        print("\n" + "="*80)
        print("📊 EVALUATING ALL MODELS")
        print("="*80)
        
        for name, model in self.models.items():
            self.results[name] = model.evaluate(X_test_text, y_test)
    
    def get_best_model(self):
        """
        Get best performing model based on F1-score.
        
        Returns the model with the highest F1-score, which balances precision
        and recall for multi-class sentiment classification.
        
        Returns:
        --------
        tuple
            (model_name, model_instance, f1_score)
        
        Example:
        -------
        >>> comparator = ModelComparator()
        >>> comparator.train_all_models(X_train, y_train)
        >>> comparator.evaluate_all_models(X_test, y_test)
        >>> name, model, score = comparator.get_best_model()
        >>> print(f"Best: {name} with F1={score:.4f}")
        """
        
        if not self.results:
            raise RuntimeError("No evaluation results. Call evaluate_all_models() first.")
        
        best_name = max(self.results, key=lambda x: self.results[x]['f1'])
        best_model = self.models[best_name]
        best_score = self.results[best_name]['f1']
        
        return best_name, best_model, best_score
    
    def compare_models(self):
        """
        Print detailed comparison table of all models.
        
        Displays a formatted table comparing accuracy, precision, recall, and
        F1-score for all trained models, highlighting the best performer.
        """
        
        if not self.results:
            raise RuntimeError("No evaluation results. Call evaluate_all_models() first.")
        
        print("\n" + "="*80)
        print("🏆 MODEL COMPARISON RESULTS")
        print("="*80 + "\n")
        
        print(f"{'Model':<25} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print("-" * 80)
        
        for name, scores in self.results.items():
            model_display = self.models[name].model_name
            print(f"{model_display:<25} {scores['accuracy']:<12.4f} "
                  f"{scores['precision']:<12.4f} {scores['recall']:<12.4f} "
                  f"{scores['f1']:<12.4f}")
        
        best_name, _, best_score = self.get_best_model()
        print("\n" + "="*80)
        print(f"🏅 Best Model: {self.models[best_name].model_name}")
        print(f"   F1-Score: {best_score:.4f}")
        print("="*80)
    
    def get_comparison_df(self):
        """
        Return comparison results as pandas DataFrame.
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with models as rows and metrics as columns
        
        Example:
        -------
        >>> comparator = ModelComparator()
        >>> comparator.train_all_models(X_train, y_train)
        >>> comparator.evaluate_all_models(X_test, y_test)
        >>> df = comparator.get_comparison_df()
        >>> df.to_csv('model_comparison.csv')
        """
        
        data = []
        for name, scores in self.results.items():
            data.append({
                'Model': self.models[name].model_name,
                'Accuracy': scores['accuracy'],
                'Precision': scores['precision'],
                'Recall': scores['recall'],
                'F1-Score': scores['f1']
            })
        
        return pd.DataFrame(data)
    
    def save_best_model(self, filepath):
        """
        Save best performing model to disk.
        
        Parameters:
        -----------
        filepath : str
            Path to save the best model
        
        Example:
        -------
        >>> comparator = ModelComparator()
        >>> comparator.train_all_models(X_train, y_train)
        >>> comparator.evaluate_all_models(X_test, y_test)
        >>> comparator.save_best_model('models/best_model.pkl')
        """
        
        _, best_model, _ = self.get_best_model()
        best_model.save(filepath)


if __name__ == "__main__":
    """Example usage documentation"""
    print(__doc__)
    print("\nModel Module - Sentiment Analysis")
    print("="*80)
    print("\nUsage Examples:")
    print("\n1. Single Model Training:")
    print("   from model import SentimentModel")
    print("   model = SentimentModel('logistic')")
    print("   model.train(X_train, y_train)")
    print("   scores = model.evaluate(X_test, y_test)")
    print("")
    print("2. Multi-Model Comparison:")
    print("   from model import ModelComparator")
    print("   comparator = ModelComparator()")
    print("   comparator.train_all_models(X_train, y_train)")
    print("   comparator.evaluate_all_models(X_test, y_test)")
    print("   comparator.compare_models()")

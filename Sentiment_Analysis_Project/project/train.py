"""
MAIN TRAINING SCRIPT - Train on Real Twitter Data
==================================================

This is the main training pipeline for the sentiment analysis project.

Training Pipeline:
-----------------
1. Load real Twitter data from two CSV files (Kaggle)
2. Preprocess text (lowercase, remove URLs, tokenize, remove stopwords)
3. Split data into 80% training and 20% testing sets
4. Train 3 models: Logistic Regression, Naive Bayes, and Linear SVM
5. Evaluate all models on identical test set
6. Compare model performance and identify best model
7. Save all models to disk for deployment

Data Source:
-----------
- twitter_training.csv (~9.85 MB) - main training data
- twitter_validation.csv (~0.17 MB) - validation data
- Total: 61,949 real Twitter samples → 55,179 balanced samples

Models Trained:
--------------
1. Logistic Regression (best accuracy, good generalization)
2. Multinomial Naive Bayes (fast, probabilistic)
3. Linear SVM (good for high-dimensional data)

Feature Engineering:
-------------------
- TF-IDF Vectorization with max_features=5000
- N-grams: unigrams and bigrams (1,2)
- Minimum document frequency: 2
- Maximum document frequency: 0.8

Performance Target:
------------------
- Train set: 44,143 samples (80%)
- Test set: 11,036 samples (20%)
- Target accuracy: >0.75 (75%)

Output:
------
- sentiment_model_logistic.pkl - Best model (Logistic Regression)
- sentiment_model_naive_bayes.pkl - Naive Bayes model
- sentiment_model_svm.pkl - Linear SVM model
- tfidf_vectorizer.pkl - Fitted TF-IDF vectorizer
- dataset.csv - Preprocessed and balanced dataset
- models_comparison.csv - Comparison of all 3 models

Usage:
-----
    python train.py

    # To deploy the best model
    streamlit run web_app.py

Author: Sentiment Analysis Team
Version: 2.0
Date: 2026
"""

import os
import sys
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))

from dataset import load_kaggle_twitter_data
from preprocessing import preprocess_dataframe
from model import SentimentModel, ModelComparator
import joblib


def display_dataset_info(df):
    """
    Display comprehensive dataset information.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with 'sentiment' column
    """
    print("\n📊 Dataset Information:")
    print(f"  Total samples: {len(df):,}")
    print(f"\n  Sentiment Distribution:")
    print(f"  {'Class':<15} {'Count':<10} {'Percentage':<10}")
    print(f"  {'-'*35}")
    
    sentiment_map = {-1: 'Negative', 0: 'Neutral', 1: 'Positive'}
    for sentiment in sorted(df['sentiment'].unique()):
        count = len(df[df['sentiment'] == sentiment])
        percentage = (count / len(df)) * 100
        print(f"  {sentiment_map[sentiment]:<15} {count:<10,} {percentage:>6.2f}%")


def display_preprocessing_samples(df, num_samples=3):
    """
    Display sample text preprocessing transformations.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with 'text' and 'cleaned_text' columns
    num_samples : int
        Number of samples to display
    """
    print("\n🔍 Preprocessing Examples:")
    print(f"  Showing {num_samples} samples:\n")
    
    for idx in range(min(num_samples, len(df))):
        original = df.iloc[idx]['text'][:100]
        cleaned = df.iloc[idx]['cleaned_text'][:100]
        print(f"  Original ({len(df.iloc[idx]['text'])} chars):")
        print(f"    → {original}...")
        print(f"  Cleaned ({len(df.iloc[idx]['cleaned_text'])} chars):")
        print(f"    → {cleaned}...")
        print()


def display_split_info(X_train, X_test, y_train, y_test):
    """
    Display train-test split information.
    
    Parameters:
    -----------
    X_train, X_test : array-like
        Training and test text data
    y_train, y_test : array-like
        Training and test labels
    """
    print("\n📋 Data Split (80/20):")
    print(f"  Training samples: {len(X_train):,}")
    print(f"  Testing samples:  {len(X_test):,}")
    print(f"  Total samples:    {len(X_train) + len(X_test):,}")
    print(f"\n  Training sentiment distribution:")
    unique, counts = np.unique(y_train, return_counts=True)
    sentiment_map = {-1: 'Negative', 0: 'Neutral', 1: 'Positive'}
    for sent, count in zip(unique, counts):
        print(f"    - {sentiment_map[sent]}: {count:,}")


def main():
    """
    Main training pipeline.
    
    Orchestrates the entire training workflow:
    1. Load and explore data
    2. Preprocess text
    3. Split train/test
    4. Train all 3 models
    5. Evaluate and compare
    6. Save best model
    """
    
    print("\n" + "="*80)
    print("🚀 SENTIMENT ANALYSIS - REAL TWITTER DATA TRAINING PIPELINE")
    print("="*80)
    
    # ============================================================================
    # STEP 1: LOAD TWITTER DATASET
    # ============================================================================
    print("\n[STEP 1] 📥 Loading Real Twitter Dataset...")
    df = load_kaggle_twitter_data()
    display_dataset_info(df)
    
    # ============================================================================
    # STEP 2: TEXT PREPROCESSING
    # ============================================================================
    print("\n[STEP 2] 🔧 Text Preprocessing...")
    df = preprocess_dataframe(df, 'text', 'cleaned_text')
    display_preprocessing_samples(df, num_samples=3)
    print("✓ Text preprocessing complete!")
    
    # ============================================================================
    # STEP 3: SPLIT DATA
    # ============================================================================
    print("\n[STEP 3] ✂️ Splitting Data (80/20 train/test)...")
    X = df['cleaned_text'].values
    y = df['sentiment'].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    display_split_info(X_train, X_test, y_train, y_test)
    
    # ============================================================================
    # STEP 4: TRAIN ALL 3 MODELS
    # ============================================================================
    print("\n[STEP 4] 🤖 Training All 3 Models...")
    comparator = ModelComparator()
    comparator.train_all_models(X_train, y_train)
    
    # ============================================================================
    # STEP 5: EVALUATE ALL MODELS
    # ============================================================================
    print("\n[STEP 5] 📊 Evaluating All Models...")
    comparator.evaluate_all_models(X_test, y_test)
    
    # ============================================================================
    # STEP 6: COMPARE MODELS
    # ============================================================================
    print("\n[STEP 6] 🏆 Model Comparison...")
    comparator.compare_models()
    
    # ============================================================================
    # STEP 7: SAVE ALL MODELS
    # ============================================================================
    print("\n[STEP 7] 💾 Saving Models...")
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Save all models
    for model_name, model in comparator.models.items():
        filepath = f'models/sentiment_model_{model_name}.pkl'
        model.save(filepath)
    
    # Save vectorizer
    vectorizer = comparator.models['logistic'].vectorizer
    joblib.dump(vectorizer, 'models/tfidf_vectorizer.pkl')
    print("✓ TF-IDF Vectorizer saved: models/tfidf_vectorizer.pkl")
    
    # Save comparison results to CSV
    comparison_df = comparator.get_comparison_df()
    comparison_df.to_csv('models_comparison.csv', index=False)
    print("✓ Model comparison saved: models_comparison.csv")
    
    # ============================================================================
    # STEP 8: SAVE BEST MODEL FOR DEPLOYMENT
    # ============================================================================
    print("\n[STEP 8] 🏅 Preparing Best Model for Deployment...")
    best_name, best_model, best_score = comparator.get_best_model()
    
    # Save best model with simple names for web app
    best_model.save('sentiment_model.pkl')
    joblib.dump(best_model.vectorizer, 'tfidf_vectorizer.pkl')
    
    print(f"\n✓ Best model: {best_model.model_name}")
    print(f"✓ F1-Score: {best_score:.4f}")
    print("✓ Saved for deployment:")
    print("  - sentiment_model.pkl")
    print("  - tfidf_vectorizer.pkl")
    
    # ============================================================================
    # FINAL SUMMARY
    # ============================================================================
    print("\n" + "="*80)
    print("✅ TRAINING COMPLETE - ALL MODELS TRAINED AND READY!")
    print("="*80)
    
    print("\n📁 Output Files:")
    print("  ✓ models/sentiment_model_logistic.pkl")
    print("  ✓ models/sentiment_model_naive_bayes.pkl")
    print("  ✓ models/sentiment_model_svm.pkl")
    print("  ✓ models/tfidf_vectorizer.pkl")
    print("  ✓ sentiment_model.pkl (best model for deployment)")
    print("  ✓ tfidf_vectorizer.pkl (for web app)")
    print("  ✓ models_comparison.csv (performance comparison)")
    
    print("\n🚀 Next Steps:")
    print("  1. Deploy best model: streamlit run web_app.py")
    print("  2. Or use best model directly:")
    print("     from model import SentimentModel")
    print("     model = SentimentModel.load('sentiment_model.pkl')")
    print("     predictions = model.predict(['Great product!'])")
    
    print("\n📊 Training Statistics:")
    print(f"  • Real Twitter samples trained: {len(df):,}")
    print(f"  • Training samples: {len(X_train):,}")
    print(f"  • Testing samples: {len(X_test):,}")
    print(f"  • Models trained: 3 (Logistic Regression, Naive Bayes, Linear SVM)")
    print(f"  • Best model: {best_model.model_name}")
    print(f"  • Best accuracy: {comparator.results[best_name]['accuracy']:.4f}")
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()

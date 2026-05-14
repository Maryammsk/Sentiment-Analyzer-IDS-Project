"""
Dataset Management Module - Twitter Data Only
==============================================

This module handles loading and managing Twitter sentiment analysis data
from Kaggle datasets. It provides utilities for:
- Loading Twitter CSV files (training and validation sets)
- Balancing multi-class sentiment data
- Validating data integrity
- Displaying dataset statistics

Data Source:
-----------
Kaggle Twitter Sentiment Dataset
- twitter_training.csv: Main training data (~9.85 MB, 61,949 samples)
- twitter_validation.csv: Validation data (~0.17 MB)

Format:
------
CSV format with columns: [tweet_id, company/topic, sentiment, tweet_text]

Sentiment Classes:
-----------------
- Positive: 1
- Neutral: 0  
- Negative: -1
- Irrelevant: Removed/ignored

Data Processing:
---------------
- Combines both CSV files into single dataset
- Maps sentiment labels to numeric values (-1, 0, 1)
- Removes 'Irrelevant' class
- Balances classes by stratified sampling
- Cleans text by removing extra quotes/whitespace

Key Functions:
--------------
load_kaggle_twitter_data()
    Load and balance Twitter data from Kaggle CSV files
load_dataset()
    Load cached or raw Twitter data
get_dataset_info()
    Display comprehensive dataset statistics

Dependencies:
-----------
- pandas: Data loading and manipulation
- os: File path management

Important Notes:
---------------
1. NO SYNTHETIC DATA - All 100% real Twitter samples
2. File paths: Looks in ../data/ folder (one level up from project/)
3. Automatic class balancing to ensure equal representation
4. Dataset cached to dataset.csv after loading

Author: Sentiment Analysis Team
Version: 2.0
Date: 2026
"""

import pandas as pd
import numpy as np
import os


def load_kaggle_twitter_data():
    """
    Load and balance Kaggle Twitter sentiment data.
    
    Loads Twitter sentiment data from two Kaggle CSV files, combines them,
    maps sentiment labels to numeric values, removes 'Irrelevant' class,
    and balances classes by stratified random sampling.
    
    File Discovery Logic:
    --------------------
    1. Looks in ../data/ folder (one level up from project/)
    2. Falls back to project folder itself
    3. Raises FileNotFoundError if files not found
    
    Expected Files:
    ---------------
    twitter_training.csv
        - Format: [tweet_id, company/topic, sentiment, tweet_text]
        - Size: ~9.85 MB
        - Samples: ~61,000
    
    twitter_validation.csv
        - Format: Same as training file
        - Size: ~0.17 MB
        - Samples: ~900
    
    Sentiment Labels in CSV:
    -----------------------
    - 'Positive': Positive sentiment
    - 'Neutral': Neutral sentiment
    - 'Negative': Negative sentiment
    - 'Irrelevant': Irrelevant/spam (removed)
    
    Return Value Mapping:
    -------------------
    - Positive → 1
    - Neutral → 0
    - Negative → -1
    
    Processing Steps:
    ----------------
    1. Locate CSV files in filesystem
    2. Read both CSV files with no header
    3. Concatenate train and validation datasets
    4. Extract sentiment (col 2) and text (col 3)
    5. Map sentiment labels to numeric values
    6. Remove 'Irrelevant' class (NaN after mapping)
    7. Clean text: strip whitespace and quotes
    8. Balance classes: sample equal numbers from each
    9. Save balanced dataset to dataset.csv
    10. Return balanced DataFrame
    
    Returns:
    --------
    pd.DataFrame
        Balanced dataset with columns:
        - 'sentiment': numeric label (-1, 0, 1)
        - 'text': preprocessed tweet text
        
        Properties:
        - Total rows: ~55,000 (balanced from 61,949 raw samples)
        - Rows per sentiment class: ~18,300 each
        - No missing values (NaN removed)
        - All text cleaned and normalized
    
    Raises:
    ------
    FileNotFoundError
        If Twitter CSV files cannot be located
    
    Example:
    -------
    >>> df = load_kaggle_twitter_data()
    >>> print(len(df))
    55179
    >>> print(df['sentiment'].value_counts())
    1    18393
    0    18393
    -1   18393
    Name: sentiment, dtype: int64
    
    Notes:
    -----
    - This is the authoritative data loading function
    - All data is 100% real Twitter samples (no synthetic data)
    - Balancing ensures equal representation in training
    - Results are cached to dataset.csv for fast reloading
    """
    
    # Get the parent directory of the script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    
    # First try data folder (one level up from project folder)
    train_path = os.path.join(parent_dir, "data", "twitter_training.csv")
    val_path = os.path.join(parent_dir, "data", "twitter_validation.csv")
    
    # If not found, try project folder
    if not os.path.exists(train_path) or not os.path.exists(val_path):
        train_path = os.path.join(script_dir, "twitter_training.csv")
        val_path = os.path.join(script_dir, "twitter_validation.csv")
    
    # If still not found, raise error with helpful information
    if not os.path.exists(train_path) or not os.path.exists(val_path):
        raise FileNotFoundError(
            f"Twitter data files not found!\n"
            f"Expected one of:\n"
            f"  Option 1: ../data/twitter_training.csv & ../data/twitter_validation.csv\n"
            f"            (from project folder)\n"
            f"  Option 2: twitter_training.csv & twitter_validation.csv\n"
            f"            (in project folder)\n"
            f"\nSearched at:\n"
            f"  - {train_path}\n"
            f"  - {val_path}\n"
            f"\nPlease download Twitter data from Kaggle and place files in data/ folder."
        )
    
    print("="*70)
    print("📥 LOADING KAGGLE TWITTER SENTIMENT DATA")
    print("="*70)
    
    # Read the CSV files (no header)
    print(f"\n✓ Loading training data: {train_path}")
    df_train = pd.read_csv(train_path, header=None)
    print(f"  Loaded {len(df_train):,} samples")
    
    print(f"\n✓ Loading validation data: {val_path}")
    df_val = pd.read_csv(val_path, header=None)
    print(f"  Loaded {len(df_val):,} samples")
    
    # Combine train and validation
    df = pd.concat([df_train, df_val], ignore_index=True)
    print(f"\n✓ Combined total: {len(df):,} samples")
    
    # Columns: [0]=tweet_id, [1]=company/topic, [2]=sentiment, [3]=tweet_text
    df = df[[2, 3]].copy()
    df.columns = ['sentiment', 'text']
    
    # Convert sentiment labels to numeric: Positive=1, Neutral=0, Negative=-1
    sentiment_map = {'Positive': 1, 'Neutral': 0, 'Negative': -1}
    df['sentiment'] = df['sentiment'].map(sentiment_map)
    
    # Count and remove 'Irrelevant' class (mapped to NaN)
    irrelevant_count = df['sentiment'].isna().sum()
    if irrelevant_count > 0:
        print(f"✓ Removing 'Irrelevant' class: {irrelevant_count:,} samples")
        df = df.dropna()
    
    print(f"✓ After label mapping and removal: {len(df):,} samples")
    
    # Display original distribution
    print(f"\n📊 Original sentiment distribution:")
    print(f"  Positive:  {len(df[df['sentiment'] == 1]):,} samples")
    print(f"  Neutral:   {len(df[df['sentiment'] == 0]):,} samples")
    print(f"  Negative:  {len(df[df['sentiment'] == -1]):,} samples")
    
    # Clean up text - remove extra quotes and whitespace
    df['text'] = df['text'].str.strip().str.strip('"')
    
    # Balance the dataset by taking equal samples from each class
    min_class = df['sentiment'].value_counts().min()
    print(f"\n🔧 Balancing dataset to {min_class:,} samples per class...")
    
    dfs = []
    for sentiment in [-1, 0, 1]:
        dfs.append(df[df['sentiment'] == sentiment].sample(n=min_class, random_state=42))
    df_balanced = pd.concat(dfs, ignore_index=True)
    
    print(f"✓ Balanced dataset: {len(df_balanced):,} samples")
    print(f"  ({min_class:,} per sentiment class)")
    
    # Display balanced distribution
    print(f"\n📊 Balanced sentiment distribution:")
    print(f"  Positive:  {len(df_balanced[df_balanced['sentiment'] == 1]):,} samples")
    print(f"  Neutral:   {len(df_balanced[df_balanced['sentiment'] == 0]):,} samples")
    print(f"  Negative:  {len(df_balanced[df_balanced['sentiment'] == -1]):,} samples")
    
    # Save as local dataset
    df_balanced.to_csv('dataset.csv', index=False)
    print(f"\n✓ Saved balanced dataset to dataset.csv")
    print("="*70)
    
    return df_balanced


def load_dataset():
    """
    Load Twitter sentiment dataset.
    
    First attempts to load cached dataset from dataset.csv (fastest).
    If cache doesn't exist, loads and balances raw Kaggle Twitter data
    and saves to cache.
    
    Preferred Order:
    ----------------
    1. dataset.csv (cached, fastest)
    2. Load raw Twitter CSV files and balance (slower, creates cache)
    
    Returns:
    --------
    pd.DataFrame
        Dataset with columns:
        - 'sentiment': numeric label (-1, 0, 1)
        - 'text': tweet text
        
        All NaN values removed, ready for preprocessing.
    
    Example:
    -------
    >>> df = load_dataset()
    >>> print(len(df))
    55179
    
    Notes:
    -----
    - Removes any NaN values from dataset
    - Returns same structure regardless of load source
    - Use load_kaggle_twitter_data() to force reload from source
    """
    
    if os.path.exists('dataset.csv'):
        print("✓ Loading cached dataset from dataset.csv...")
        df = pd.read_csv('dataset.csv')
    else:
        print("✓ Loading raw Twitter data (will be cached)...")
        df = load_kaggle_twitter_data()
    
    # Remove any rows with NaN values
    nan_count = df.isna().sum().sum()
    if nan_count > 0:
        print(f"  Removing {nan_count} rows with NaN values")
        df = df.dropna()
    
    print(f"✓ Dataset ready: {len(df):,} samples\n")
    return df


def get_dataset_info(df):
    """
    Display comprehensive dataset statistics and information.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with 'sentiment' and 'text' columns
    
    Output:
    ------
    Prints formatted table with:
    - DataFrame shape and columns
    - First 5 rows
    - Class distribution with counts and percentages
    - Text length statistics
    - Sentiment mapping reference
    
    Example:
    -------
    >>> from dataset import load_dataset, get_dataset_info
    >>> df = load_dataset()
    >>> get_dataset_info(df)
    """
    
    print("\n" + "="*70)
    print("📊 DATASET INFORMATION")
    print("="*70)
    
    print(f"\n📋 Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")
    
    print(f"\n🔍 First 5 rows:")
    print(df.head())
    
    print(f"\n📊 Class Distribution:")
    sentiment_names = {-1: 'Negative', 0: 'Neutral', 1: 'Positive'}
    for sentiment in sorted(df['sentiment'].unique()):
        count = len(df[df['sentiment'] == sentiment])
        percentage = (count / len(df)) * 100
        print(f"  {sentiment_names[sentiment]:>10}: {count:>7,} samples ({percentage:>5.2f}%)")
    
    print(f"\n📏 Text Length Statistics:")
    df['text_length'] = df['text'].str.len()
    print(f"  Mean:   {df['text_length'].mean():.0f} characters")
    print(f"  Median: {df['text_length'].median():.0f} characters")
    print(f"  Min:    {df['text_length'].min()} characters")
    print(f"  Max:    {df['text_length'].max()} characters")
    
    print(f"\n🏷️ Sentiment Mapping:")
    print(f"  -1 = Negative")
    print(f"   0 = Neutral")
    print(f"   1 = Positive")
    
    print(f"\n✓ Data Source: Kaggle Twitter Sentiment Dataset")
    print(f"✓ No synthetic data - 100% real Twitter samples")
    print("="*70 + "\n")


if __name__ == "__main__":
    """Example usage"""
    print(__doc__)
    print("\nExample Usage:")
    print("  from dataset import load_dataset, get_dataset_info")
    print("  df = load_dataset()")
    print("  get_dataset_info(df)")

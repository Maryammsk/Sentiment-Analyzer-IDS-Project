"""
Exploratory Data Analysis (EDA) Module
======================================

This module performs comprehensive exploratory data analysis on the Twitter sentiment dataset.
It loads both twitter_training.csv and twitter_validation.csv, performs detailed analysis,
and generates visualizations.

Author: Sentiment Analysis Team
Date: 2026
Version: 1.0

Key Functions:
--------------
load_twitter_data() -> pd.DataFrame
    Load both training and validation Twitter datasets
    
perform_eda(df) -> dict
    Comprehensive EDA including statistics, distributions, and visualizations
    
generate_visualizations(df, output_path='EDA_visualizations.png')
    Create 2x2 subplot with class distribution, text length, word count distributions
    
print_dataset_summary(df)
    Print detailed dataset statistics and info
    
print_class_distribution(df)
    Print sentiment class distribution and percentages
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# Configure plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)


def load_twitter_data():
    """
    Load and combine Twitter sentiment datasets from CSV files.
    
    Loads twitter_training.csv and twitter_validation.csv from the data folder,
    combines them, and performs initial data cleaning.
    
    Expected CSV format (tab-separated):
    - Column 0: Tweet ID
    - Column 1: Company/Topic
    - Column 2: Sentiment (Positive, Negative, Neutral, Irrelevant)
    - Column 3: Tweet text
    
    Returns:
    --------
    pd.DataFrame
        Combined dataset with columns ['sentiment', 'text']
        Sentiment mapping: Positive=1, Neutral=0, Negative=-1, Irrelevant=NaN (removed)
        
    Raises:
    -------
    FileNotFoundError
        If Twitter CSV files are not found in data folder
    """
    
    data_folder = Path(__file__).parent / 'data'
    train_path = data_folder / 'twitter_training.csv'
    val_path = data_folder / 'twitter_validation.csv'
    
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Twitter data files not found!\n"
            f"Expected: {train_path}\n"
            f"Expected: {val_path}"
        )
    
    print("📥 Loading Twitter datasets...")
    print(f"  Training: {train_path}")
    print(f"  Validation: {val_path}")
    
    # Load both files (no header, tab-separated)
    df_train = pd.read_csv(train_path, sep='\t', header=None, on_bad_lines='skip', engine='python')
    df_val = pd.read_csv(val_path, sep='\t', header=None, on_bad_lines='skip', engine='python')
    
    print(f"  ✓ Training set: {len(df_train)} rows")
    print(f"  ✓ Validation set: {len(df_val)} rows")
    
    # Combine datasets
    df = pd.concat([df_train, df_val], ignore_index=True)
    print(f"  ✓ Combined: {len(df)} rows")
    
    # Extract sentiment (column 2) and text (column 3)
    df = df[[2, 3]].copy()
    df.columns = ['sentiment', 'text']
    
    # Map sentiment labels to numeric values
    sentiment_map = {
        'Positive': 1,
        'Neutral': 0,
        'Negative': -1,
        'Irrelevant': np.nan
    }
    
    df['sentiment'] = df['sentiment'].map(sentiment_map)
    
    # Remove Irrelevant (NaN) entries
    df = df.dropna()
    print(f"  ✓ After removing Irrelevant: {len(df)} rows")
    
    # Clean text: remove extra quotes and whitespace
    df['text'] = df['text'].str.strip().str.strip('"')
    
    print(f"✅ Dataset loaded successfully: {len(df)} samples\n")
    
    return df


def print_dataset_summary(df):
    """
    Print comprehensive dataset information and statistics.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataset with 'sentiment' and 'text' columns
    """
    
    print("\n" + "="*80)
    print("DATASET SUMMARY")
    print("="*80)
    
    print(f"\n📊 Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"💾 Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    print(f"\n📝 Columns:")
    for col in df.columns:
        print(f"  - {col}: {df[col].dtype}")
    
    print(f"\n❓ Missing Values:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print(f"  ✓ No missing values")
    else:
        print(missing[missing > 0])
    
    print(f"\n📈 Text Statistics:")
    df['text_length'] = df['text'].fillna('').apply(len)
    df['word_count'] = df['text'].fillna('').apply(lambda x: len(x.split()))
    
    print(f"  Text Length (characters):")
    print(f"    Min: {df['text_length'].min()}, Max: {df['text_length'].max()}")
    print(f"    Mean: {df['text_length'].mean():.1f}, Median: {df['text_length'].median():.1f}")
    
    print(f"  Word Count:")
    print(f"    Min: {df['word_count'].min()}, Max: {df['word_count'].max()}")
    print(f"    Mean: {df['word_count'].mean():.1f}, Median: {df['word_count'].median():.1f}")


def print_class_distribution(df):
    """
    Print detailed class distribution and statistics.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataset with 'sentiment' column
    """
    
    print("\n" + "="*80)
    print("CLASS DISTRIBUTION")
    print("="*80)
    
    sentiment_map = {-1: 'Negative', 0: 'Neutral', 1: 'Positive'}
    
    dist = df['sentiment'].value_counts().sort_index()
    total = len(df)
    
    print(f"\nTotal Samples: {total}\n")
    
    for sentiment_val, count in dist.items():
        name = sentiment_map.get(sentiment_val, f'Unknown ({sentiment_val})')
        percentage = (count / total) * 100
        bar = '█' * int(percentage / 2)
        print(f"  {name:12} : {count:6} ({percentage:5.2f}%) {bar}")
    
    print(f"\n✓ Class Balance: {dist.max() - dist.min()} difference")
    if dist.max() == dist.min():
        print(f"  Perfect balance! ✅")


def generate_visualizations(df, output_path='EDA_visualizations.png'):
    """
    Generate comprehensive EDA visualizations in 2x2 subplot layout.
    
    Creates four subplots:
    1. Top-left: Class distribution (bar chart)
    2. Top-right: Text length distribution by sentiment (boxplot)
    3. Bottom-left: Word count distribution by sentiment (boxplot)
    4. Bottom-right: Overall text length histogram
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataset
    output_path : str
        Path to save the visualization
    """
    
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)
    
    # Calculate statistics
    df['text_length'] = df['text'].fillna('').apply(len)
    df['word_count'] = df['text'].fillna('').apply(lambda x: len(x.split()))
    
    sentiment_map = {-1: 'Negative', 0: 'Neutral', 1: 'Positive'}
    df['sentiment_label'] = df['sentiment'].map(sentiment_map)
    
    # Create figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Class Distribution (top-left)
    print("\n  1️⃣  Creating class distribution plot...")
    class_counts = df['sentiment_label'].value_counts().sort_index()
    colors = ['#dc3545', '#6c757d', '#28a745']  # Red, Gray, Green
    axes[0, 0].bar(class_counts.index, class_counts.values, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    axes[0, 0].set_title('Sentiment Class Distribution', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Number of Samples', fontsize=12)
    axes[0, 0].set_xlabel('Sentiment', fontsize=12)
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, (idx, val) in enumerate(class_counts.items()):
        axes[0, 0].text(i, val + 100, str(val), ha='center', va='bottom', fontweight='bold')
    
    # 2. Text Length by Sentiment (top-right)
    print("  2️⃣  Creating text length boxplot...")
    sentiment_labels = ['Negative', 'Neutral', 'Positive']
    text_data = [df[df['sentiment'] == s]['text_length'].values for s in [-1, 0, 1]]
    
    bp = axes[0, 1].boxplot(text_data, labels=sentiment_labels, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    axes[0, 1].set_title('Text Length Distribution by Sentiment', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('Number of Characters', fontsize=12)
    axes[0, 1].set_xlabel('Sentiment', fontsize=12)
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    # 3. Word Count by Sentiment (bottom-left)
    print("  3️⃣  Creating word count boxplot...")
    word_data = [df[df['sentiment'] == s]['word_count'].values for s in [-1, 0, 1]]
    
    bp2 = axes[1, 0].boxplot(word_data, labels=sentiment_labels, patch_artist=True)
    for patch, color in zip(bp2['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    axes[1, 0].set_title('Word Count Distribution by Sentiment', fontsize=14, fontweight='bold')
    axes[1, 0].set_ylabel('Number of Words', fontsize=12)
    axes[1, 0].set_xlabel('Sentiment', fontsize=12)
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    # 4. Overall Text Length Histogram (bottom-right)
    print("  4️⃣  Creating text length histogram...")
    axes[1, 1].hist(df['text_length'], bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    axes[1, 1].axvline(df['text_length'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["text_length"].mean():.0f}')
    axes[1, 1].axvline(df['text_length'].median(), color='green', linestyle='--', linewidth=2, label=f'Median: {df["text_length"].median():.0f}')
    axes[1, 1].set_title('Overall Text Length Distribution', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Number of Characters', fontsize=12)
    axes[1, 1].set_ylabel('Frequency', fontsize=12)
    axes[1, 1].legend()
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    # Save figure
    plt.suptitle('Twitter Sentiment Dataset - Exploratory Data Analysis', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n  ✓ Visualization saved: {output_path}")
    plt.close()


def perform_eda(df):
    """
    Perform comprehensive exploratory data analysis.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataset
        
    Returns:
    --------
    dict
        Dictionary containing EDA results and statistics
    """
    
    print("\n" + "="*80)
    print("PERFORMING EXPLORATORY DATA ANALYSIS")
    print("="*80)
    
    # Basic statistics
    print_dataset_summary(df)
    
    # Class distribution
    print_class_distribution(df)
    
    # Sample examples
    print("\n" + "="*80)
    print("SAMPLE EXAMPLES FROM EACH CLASS")
    print("="*80)
    
    sentiment_map = {-1: 'Negative', 0: 'Neutral', 1: 'Positive'}
    
    for sentiment_val, name in sentiment_map.items():
        print(f"\n🔹 {name} Sentiment Examples:")
        examples = df[df['sentiment'] == sentiment_val]['text'].head(2)
        for i, text in enumerate(examples, 1):
            preview = text[:100] + "..." if len(text) > 100 else text
            print(f"  {i}. {preview}")
    
    # Generate visualizations
    generate_visualizations(df, output_path='EDA_visualizations.png')
    
    print("\n" + "="*80)
    print("✅ EDA COMPLETE")
    print("="*80)
    
    return {
        'total_samples': len(df),
        'shape': df.shape,
        'class_distribution': df['sentiment'].value_counts().to_dict(),
        'missing_values': df.isnull().sum().to_dict()
    }


if __name__ == "__main__":
    """Main execution: Load data and perform EDA"""
    try:
        df = load_twitter_data()
        eda_results = perform_eda(df)
        print("\n✅ EDA Analysis complete!")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

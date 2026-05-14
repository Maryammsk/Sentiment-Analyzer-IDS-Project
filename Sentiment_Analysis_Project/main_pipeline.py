"""
Main Pipeline Script
====================
Complete sentiment analysis pipeline from data loading to model evaluation.

Flow:
  Dataset → EDA → Preprocessing → Feature Engineering → Model Training → Evaluation
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# Add project to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'project'))

from project.dataset import load_kaggle_twitter_data, load_dataset, get_dataset_info
from project.preprocessing import preprocess_text
from project.feature_engineering import FeatureEngineer
from project.model import SentimentModel, ModelComparator
from project.evaluation import ModelEvaluator, generate_evaluation_report


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def exploratory_data_analysis(df):
    """
    Perform comprehensive exploratory data analysis.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataset
    """
    print("\n" + "="*80)
    print("STEP 1: EXPLORATORY DATA ANALYSIS (EDA)")
    print("="*80 + "\n")
    
    # Dataset info
    get_dataset_info(df)
    
    # Sample data
    print("\n" + "="*80)
    print("SAMPLE DATA FROM EACH SENTIMENT CLASS")
    print("="*80 + "\n")
    for sentiment in sorted(df['sentiment'].unique()):
        print(f"\nSentiment: {sentiment}")
        sample = df[df['sentiment'] == sentiment].head(1)
        if len(sample) > 0:
            print(f"  Text: {sample['text'].values[0][:100]}...")
        print()
    
    # Text length analysis
    print("\n" + "="*80)
    print("TEXT LENGTH ANALYSIS")
    print("="*80 + "\n")
    
    df['text_length'] = df['text'].fillna('').apply(len)
    df['word_count'] = df['text'].fillna('').apply(lambda x: len(x.split()))
    
    print(f"Text Length Statistics:")
    print(f"  Min: {df['text_length'].min()}")
    print(f"  Max: {df['text_length'].max()}")
    print(f"  Mean: {df['text_length'].mean():.1f}")
    print(f"  Median: {df['text_length'].median():.1f}")
    
    print(f"\nWord Count Statistics:")
    print(f"  Min: {df['word_count'].min()}")
    print(f"  Max: {df['word_count'].max()}")
    print(f"  Mean: {df['word_count'].mean():.1f}")
    print(f"  Median: {df['word_count'].median():.1f}")
    
    # Create visualizations
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Class distribution
    df['sentiment'].value_counts().plot(kind='bar', ax=axes[0, 0], color='skyblue')
    axes[0, 0].set_title('Class Distribution')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_xlabel('Sentiment')
    
    # Text length by class
    df.boxplot(column='text_length', by='sentiment', ax=axes[0, 1])
    axes[0, 1].set_title('Text Length by Sentiment')
    axes[0, 1].set_xlabel('Sentiment')
    axes[0, 1].set_ylabel('Text Length')
    
    # Word count by class
    df.boxplot(column='word_count', by='sentiment', ax=axes[1, 0])
    axes[1, 0].set_title('Word Count by Sentiment')
    axes[1, 0].set_xlabel('Sentiment')
    axes[1, 0].set_ylabel('Word Count')
    
    # Text length distribution
    axes[1, 1].hist(df['text_length'], bins=30, color='green', alpha=0.7)
    axes[1, 1].set_title('Text Length Distribution')
    axes[1, 1].set_xlabel('Text Length')
    axes[1, 1].set_ylabel('Frequency')
    
    plt.suptitle('')
    plt.tight_layout()
    plt.savefig('EDA_visualizations.png', dpi=300, bbox_inches='tight')
    print("\n[OK] EDA visualizations saved as 'EDA_visualizations.png'")
    
    return df


def preprocess_data(df):
    """
    Preprocess text data.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataset
    
    Returns:
    --------
    pd.DataFrame
        Preprocessed dataset
    """
    print("\n" + "="*80)
    print("STEP 2: DATA PREPROCESSING")
    print("="*80 + "\n")
    
    # Apply preprocessing using the preprocess_dataframe function
    from project.preprocessing import preprocess_dataframe
    df_preprocessed = preprocess_dataframe(df, text_column='text', new_column='cleaned_text')
    
    print(f"\n[OK] Preprocessed {len(df_preprocessed)} texts")
    print("\nFirst few preprocessed texts:")
    for idx, text in enumerate(df_preprocessed['cleaned_text'].head(3), 1):
        print(f"{idx}. {text}\n")
    
    return df_preprocessed


def feature_engineering(df_train, df_test):
    """
    Convert text to numerical features using TF-IDF.
    
    Parameters:
    -----------
    df_train : pd.DataFrame
        Training dataset
    df_test : pd.DataFrame
        Test dataset
    
    Returns:
    --------
    tuple
        (X_train_tfidf, X_test_tfidf, tfidf_vectorizer)
    """
    print("\n" + "="*80)
    print("STEP 3: FEATURE ENGINEERING")
    print("="*80 + "\n")
    
    engineer = FeatureEngineer()
    
    # Fit TF-IDF on training data
    print("Fitting TF-IDF vectorizer...")
    engineer.fit_tfidf(df_train['cleaned_text'], max_features=3000, ngram_range=(1, 2))
    
    # Transform data
    X_train_tfidf = engineer.transform_tfidf(df_train['cleaned_text'])
    X_test_tfidf = engineer.transform_tfidf(df_test['cleaned_text'])
    
    print(f"\n[OK] TF-IDF Vectorizer fitted")
    print(f"  Training set shape: {X_train_tfidf.shape}")
    print(f"  Test set shape: {X_test_tfidf.shape}")
    print(f"  Sparsity: {1.0 - X_train_tfidf.nnz / (X_train_tfidf.shape[0] * X_train_tfidf.shape[1]):.2%}")
    
    return X_train_tfidf, X_test_tfidf, engineer.tfidf_vectorizer


def build_and_train_model(X_train, y_train, X_test, y_test):
    """
    Train sentiment analysis models and select the best one.
    
    Parameters:
    -----------
    X_train : array-like
        Training features (TF-IDF matrix)
    y_train : array-like
        Training labels
    X_test : array-like
        Test features (TF-IDF matrix)
    y_test : array-like
        Test labels
    
    Returns:
    --------
    tuple
        (best_model, comparison_df, model_comparator)
    """
    print("\n" + "="*80)
    print("STEP 4: MODEL BUILDING AND TRAINING")
    print("="*80 + "\n")
    
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.svm import LinearSVC
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    # Train models directly on pre-computed TF-IDF features
    models = {}
    results = {}
    
    # 1. Logistic Regression
    print("🔧 Training Logistic Regression...")
    lr_model = LogisticRegression(max_iter=1000, random_state=42, solver='lbfgs', class_weight='balanced')
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    results['logistic'] = {
        'accuracy': accuracy_score(y_test, lr_pred),
        'precision': precision_score(y_test, lr_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, lr_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_test, lr_pred, average='weighted', zero_division=0)
    }
    models['logistic'] = lr_model
    print(f"✓ Logistic Regression trained successfully!")
    
    # 2. Naive Bayes
    print("\n🔧 Training Naive Bayes...")
    nb_model = MultinomialNB(alpha=1.0)
    nb_model.fit(X_train, y_train)
    nb_pred = nb_model.predict(X_test)
    results['naive_bayes'] = {
        'accuracy': accuracy_score(y_test, nb_pred),
        'precision': precision_score(y_test, nb_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, nb_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_test, nb_pred, average='weighted', zero_division=0)
    }
    models['naive_bayes'] = nb_model
    print(f"✓ Naive Bayes trained successfully!")
    
    # 3. Linear SVM
    print("\n🔧 Training Linear SVM...")
    svm_model = LinearSVC(max_iter=2000, random_state=42, loss='squared_hinge', dual=False)
    svm_model.fit(X_train, y_train)
    svm_pred = svm_model.predict(X_test)
    results['svm'] = {
        'accuracy': accuracy_score(y_test, svm_pred),
        'precision': precision_score(y_test, svm_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, svm_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_test, svm_pred, average='weighted', zero_division=0)
    }
    models['svm'] = svm_model
    print(f"✓ Linear SVM trained successfully!")
    
    # Get best model
    best_name = max(results, key=lambda x: results[x]['f1'])
    best_model = models[best_name]
    
    # Print comparison
    print("\n" + "="*80)
    print("📊 MODEL COMPARISON")
    print("="*80 + "\n")
    print(f"{'Model':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 68)
    for name, metrics in results.items():
        marker = " ← BEST" if name == best_name else ""
        print(f"{name:<20} {metrics['accuracy']:<12.4f} {metrics['precision']:<12.4f} {metrics['recall']:<12.4f} {metrics['f1']:<12.4f}{marker}")
    
    # Create a wrapper for compatibility
    class BestModelWrapper:
        def __init__(self, model):
            self.model = model
            self.model_name = best_name
    
    wrapper = BestModelWrapper(best_model)
    
    # Create comparison dataframe
    comparison_df = pd.DataFrame(results).T
    
    return wrapper, comparison_df, None


def evaluate_model(best_model, X_test, y_test):
    """
    Evaluate the best model.
    
    Parameters:
    -----------
    best_model : object
        Trained model wrapper
    X_test : array-like
        Test features (TF-IDF matrix)
    y_test : array-like
        Test labels
    """
    print("\n" + "="*80)
    print("STEP 5: MODEL EVALUATION")
    print("="*80 + "\n")
    
    from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    y_pred = best_model.model.predict(X_test)
    
    # Print classification report
    classes = ['Negative', 'Neutral', 'Positive']
    print(classification_report(y_test, y_pred, target_names=classes))
    
    # Calculate metrics
    acc = accuracy_score(y_test, y_pred)
    print(f"\n✓ Model Accuracy: {acc:.2%}")
    
    # Create confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("[OK] Confusion matrix saved as 'confusion_matrix.png'")


def save_pipeline_artifacts(best_model, vectorizer):
    """
    Save model and vectorizer for later use.
    
    Parameters:
    -----------
    best_model : object
        Trained model wrapper
    vectorizer : TfidfVectorizer
        Fitted vectorizer
    """
    print("\n" + "="*80)
    print("SAVING ARTIFACTS")
    print("="*80 + "\n")
    
    import os
    import joblib
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Save model
    model_path = 'models/best_sentiment_model.pkl'
    joblib.dump(best_model.model, model_path)
    print(f"[OK] Model saved to '{model_path}'")
    
    # Save vectorizer
    vectorizer_path = 'models/tfidf_vectorizer.pkl'
    joblib.dump(vectorizer, vectorizer_path)
    print(f"[OK] Vectorizer saved to '{vectorizer_path}'")


def main():
    """
    Run the complete sentiment analysis pipeline.
    """
    print("\n" + "="*80)
    print("SENTIMENT ANALYSIS PIPELINE")
    print("="*80)
    
    # Step 1: Load dataset
    print("\nLoading dataset...")
    try:
        df = load_kaggle_twitter_data()
        print("[OK] Using REAL Twitter data from Kaggle")
    except FileNotFoundError:
        # Fallback to load_dataset which will use cached or raw data
        df = load_dataset()
        print("[OK] Dataset loaded")
    
    # Ensure column names are standardized
    if 'sentiment' in df.columns and 'text' in df.columns:
        df = df[['text', 'sentiment']]
    
    # Step 2: EDA
    df = exploratory_data_analysis(df)
    
    # Step 3: Preprocessing
    df = preprocess_data(df)
    
    # Step 4: Train-test split
    print("\n" + "="*80)
    print("TRAIN-TEST SPLIT")
    print("="*80 + "\n")
    
    X = df[['cleaned_text']]
    y = df['sentiment']
    
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Re-create dataframes for easier indexing
    df_train = pd.DataFrame({'cleaned_text': X_train_text['cleaned_text'].values, 
                             'sentiment': y_train.values})
    df_test = pd.DataFrame({'cleaned_text': X_test_text['cleaned_text'].values, 
                           'sentiment': y_test.values})
    
    print(f"Training set size: {len(df_train)}")
    print(f"Test set size: {len(df_test)}")
    print(f"Train/Test split: {len(df_train)/(len(df_train)+len(df_test)):.1%}/{len(df_test)/(len(df_train)+len(df_test)):.1%}")
    
    # Step 5: Feature Engineering
    X_train_tfidf, X_test_tfidf, vectorizer = feature_engineering(df_train, df_test)
    
    # Step 6: Model Training
    best_model, comparison_df, comparator = build_and_train_model(
        X_train_tfidf, y_train, X_test_tfidf, y_test
    )
    
    # Step 7: Model Evaluation
    evaluate_model(best_model, X_test_tfidf, y_test)
    
    # Step 8: Save artifacts
    save_pipeline_artifacts(best_model, vectorizer)
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETE!")
    print("="*80)
    print("\n[OK] Model and vectorizer saved in 'models/' directory")
    print("[OK] Visualizations saved as PNG files")
    print("[OK] Ready to use in frontend app!")
    
    return best_model, vectorizer, df


if __name__ == "__main__":
    best_model, vectorizer, df = main()

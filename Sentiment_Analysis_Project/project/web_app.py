"""
Streamlit Web Application for Twitter Sentiment Analysis
=========================================================

Interactive web interface for real-time Twitter sentiment classification.

Features:
---------
1. 🎯 Single Tweet Analysis
   - Predict sentiment for individual tweets
   - Display confidence levels
   - Show sentiment badge with color coding

2. 📊 Batch Analysis  
   - Upload CSV file with multiple tweets
   - Process entire dataset
   - Download results CSV

3. 📈 Dashboard
   - Real-time statistics
   - Sentiment distribution charts
   - Sample predictions showcase

4. 🎓 About
   - Project documentation
   - Model information
   - Data source details

Technologies:
-----------
- Streamlit: Web framework
- scikit-learn: ML models
- pandas: Data processing
- plotly: Interactive visualizations

Models:
------
- Logistic Regression: Best overall performance
- Trained on 55,179 real Twitter samples
- 3 sentiment classes: Positive, Neutral, Negative
- TF-IDF vectorization with 5000 features

Usage:
-----
    streamlit run web_app.py
    
    Then navigate to: http://localhost:8501

Author: Sentiment Analysis Team
Version: 2.0
Date: 2026
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import joblib
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Twitter Sentiment Analyzer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add custom CSS for better styling
st.markdown("""
    <style>
    .positive { color: #2ecc71; font-weight: bold; }
    .neutral { color: #3498db; font-weight: bold; }
    .negative { color: #e74c3c; font-weight: bold; }
    .metric-card { 
        padding: 20px; 
        border-radius: 10px;
        background-color: #f8f9fa;
        border-left: 4px solid #3498db;
    }
    </style>
""", unsafe_allow_html=True)


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

@st.cache_resource
def load_model_and_vectorizer():
    """
    Load trained sentiment analysis model and TF-IDF vectorizer.
    
    Caches loaded models in Streamlit session for performance.
    
    Returns:
    --------
    tuple
        (model: SentimentModel, vectorizer: TfidfVectorizer)
    """
    try:
        # Load model and vectorizer separately
        import os
        
        # Get the current directory
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(current_dir, 'sentiment_model.pkl')
        vectorizer_path = os.path.join(current_dir, 'tfidf_vectorizer.pkl')
        
        # Load using joblib
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        
        return model, vectorizer
    except FileNotFoundError as e:
        st.error(f"❌ Model files not found! {str(e)}")
        st.stop()
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        st.stop()


def predict_sentiment(text, model):
    """
    Predict sentiment for a given text.
    
    Parameters:
    -----------
    text : str
        Input tweet text
    model : SentimentModel
        Trained sentiment model
    
    Returns:
    --------
    dict
        Contains 'label', 'confidence', and 'emoji'
    """
    
    prediction = model.predict([text])[0]
    proba = model.predict_proba([text])
    
    sentiment_map = {
        -1: {'label': 'Negative', 'emoji': '😢', 'color': '#e74c3c'},
        0: {'label': 'Neutral', 'emoji': '😐', 'color': '#3498db'},
        1: {'label': 'Positive', 'emoji': '😊', 'color': '#2ecc71'}
    }
    
    result = sentiment_map[prediction].copy()
    
    # Calculate confidence (max probability)
    if proba is not None:
        result['confidence'] = float(max(proba[0]))
    else:
        result['confidence'] = 0.5
    
    return result


def format_sentiment_display(result):
    """
    Format sentiment result for display.
    
    Parameters:
    -----------
    result : dict
        Sentiment prediction result
    
    Returns:
    --------
    str
        Formatted display string with emoji and label
    """
    return f"{result['emoji']} {result['label']} ({result['confidence']:.1%})"


# ============================================================================
# MAIN APP
# ============================================================================

def main():
    """Main Streamlit application."""
    
    # Load model
    model, vectorizer = load_model_and_vectorizer()
    
    # Sidebar configuration
    st.sidebar.title("🎯 Sentiment Analyzer")
    
    # Navigation
    page = st.sidebar.radio(
        "Select Page:",
        ["🎯 Single Prediction", "📊 Batch Analysis", "📈 Dashboard", "🎓 About"]
    )
    
    # ========================================================================
    # PAGE 1: SINGLE PREDICTION
    # ========================================================================
    
    if page == "🎯 Single Prediction":
        st.title("🎯 Single Tweet Sentiment Analysis")
        
        st.markdown("""
        Predict the sentiment of a single Twitter tweet. Enter or paste
        a tweet text below to get real-time sentiment classification.
        """)
        
        # Input area
        col1, col2 = st.columns([3, 1])
        
        with col1:
            tweet_text = st.text_area(
                "Enter a tweet:",
                placeholder="e.g., 'Just got this amazing new product! Love it!'",
                height=100
            )
        
        with col2:
            predict_button = st.button("🔍 Predict", use_container_width=True)
        
        # Prediction
        if predict_button and tweet_text.strip():
            with st.spinner("🔄 Analyzing sentiment..."):
                result = predict_sentiment(tweet_text, model)
            
            # Display result
            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    "Sentiment",
                    result['label'],
                    delta=f"{result['confidence']:.1%} confidence"
                )
            
            with col2:
                st.metric(
                    "Emoji",
                    result['emoji']
                )
            
            with col3:
                st.metric(
                    "Confidence",
                    f"{result['confidence']:.1%}"
                )
            
            # Display with color coding
            st.markdown("---")
            st.subheader("📝 Processed Text:")
            st.info(f"**Original:** {tweet_text}\n\n**Processed:** {model.vectorizer.get_feature_names_out()[:5]}...")
            
            # Sentiment badge
            color = result['color']
            sentiment_html = f"""
            <div style="
                padding: 20px;
                border-radius: 10px;
                background-color: {color}20;
                border-left: 5px solid {color};
                margin: 20px 0;
            ">
                <h3 style="color: {color}; margin: 0;">
                    {result['emoji']} This tweet is {result['label'].lower()}!
                </h3>
                <p style="color: {color}; margin: 5px 0;">
                    Confidence: {result['confidence']:.1%}
                </p>
            </div>
            """
            st.markdown(sentiment_html, unsafe_allow_html=True)
        
        elif predict_button and not tweet_text.strip():
            st.warning("⚠️ Please enter a tweet text!")
        
        # Sample tweets
        st.markdown("---")
        st.subheader("💡 Try Sample Tweets:")
        
        samples = {
            "Positive": [
                "Amazing product! Highly recommend to everyone!",
                "Best purchase ever! Absolutely love it!",
                "Fantastic service and great customer support!"
            ],
            "Neutral": [
                "This product is available on the website",
                "The company has a new product line",
                "We offer various options"
            ],
            "Negative": [
                "Worst experience ever. Very disappointed.",
                "Terrible quality and terrible support.",
                "Not satisfied at all. Would not recommend."
            ]
        }
        
        col1, col2, col3 = st.columns(3)
        
        for (label, col) in zip(["Positive", "Neutral", "Negative"], [col1, col2, col3]):
            with col:
                st.markdown(f"### {label}")
                for i, sample in enumerate(samples[label]):
                    if st.button(f"Try Sample {i+1}", key=f"{label}_{i}"):
                        st.session_state['sample'] = sample
    
    # ========================================================================
    # PAGE 2: BATCH ANALYSIS
    # ========================================================================
    
    elif page == "📊 Batch Analysis":
        st.title("📊 Batch Tweet Analysis")
        
        st.markdown("""
        Upload a CSV file with multiple tweets to analyze them in batch.
        The CSV should have a 'text' column with the tweets.
        """)
        
        # File upload
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=['csv'],
            help="CSV file with 'text' column containing tweets"
        )
        
        if uploaded_file is not None:
            # Load data
            df = pd.read_csv(uploaded_file)
            
            # Validate
            if 'text' not in df.columns:
                st.error("❌ CSV must have a 'text' column!")
                st.stop()
            
            st.success(f"✓ Loaded {len(df)} tweets")
            
            # Show preview
            st.subheader("📋 Data Preview:")
            st.dataframe(df.head(10))
            
            # Analyze
            if st.button("🚀 Analyze All Tweets"):
                with st.spinner(f"🔄 Analyzing {len(df)} tweets..."):
                    predictions = []
                    confidences = []
                    
                    progress_bar = st.progress(0)
                    
                    for i, text in enumerate(df['text']):
                        result = predict_sentiment(text, model)
                        sentiment_map_inv = {
                            'Negative': -1,
                            'Neutral': 0,
                            'Positive': 1
                        }
                        predictions.append(sentiment_map_inv[result['label']])
                        confidences.append(result['confidence'])
                        progress_bar.progress((i + 1) / len(df))
                    
                    df['sentiment'] = predictions
                    df['confidence'] = confidences
                
                st.success("✓ Analysis complete!")
                
                # Display results
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    positive_count = len(df[df['sentiment'] == 1])
                    st.metric("😊 Positive", positive_count, f"{positive_count/len(df)*100:.1f}%")
                
                with col2:
                    neutral_count = len(df[df['sentiment'] == 0])
                    st.metric("😐 Neutral", neutral_count, f"{neutral_count/len(df)*100:.1f}%")
                
                with col3:
                    negative_count = len(df[df['sentiment'] == -1])
                    st.metric("😢 Negative", negative_count, f"{negative_count/len(df)*100:.1f}%")
                
                # Distribution chart
                st.subheader("📊 Sentiment Distribution:")
                fig = px.pie(
                    df['sentiment'].map({-1: 'Negative', 0: 'Neutral', 1: 'Positive'}).value_counts().reset_index(),
                    values='count',
                    names='sentiment',
                    color='sentiment',
                    color_discrete_map={
                        'Positive': '#2ecc71',
                        'Neutral': '#3498db',
                        'Negative': '#e74c3c'
                    }
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Results table
                st.subheader("📝 Detailed Results:")
                st.dataframe(df[['text', 'sentiment', 'confidence']])
                
                # Download results
                csv = df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results CSV",
                    data=csv,
                    file_name="sentiment_analysis_results.csv",
                    mime="text/csv"
                )
    
    # ========================================================================
    # PAGE 3: DASHBOARD
    # ========================================================================
    
    elif page == "📈 Dashboard":
        st.title("📈 Sentiment Analysis Dashboard")
        
        st.markdown("""
        Overview of the sentiment analysis model and system statistics.
        """)
        
        # Model information
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("🤖 Model Type", "Logistic Regression")
        
        with col2:
            st.metric("📊 Training Samples", "55,179")
        
        with col3:
            st.metric("🎯 Accuracy", "75.03%")
        
        with col4:
            st.metric("📦 Features", "5,000")
        
        st.markdown("---")
        
        # System statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📋 Model Architecture")
            st.markdown("""
            - **Algorithm**: Logistic Regression
            - **Vectorizer**: TF-IDF (Term Frequency-Inverse Document Frequency)
            - **Max Features**: 5,000
            - **N-grams**: 1-2 (unigrams and bigrams)
            - **Min DF**: 2
            - **Max DF**: 0.8
            """)
        
        with col2:
            st.subheader("📊 Training Data")
            st.markdown("""
            - **Source**: Kaggle Twitter Sentiment Dataset
            - **Total Samples**: 75,682 raw
            - **After Cleaning**: 61,949 samples
            - **After Balancing**: 55,179 samples
            - **Classes**: 3 (Positive, Neutral, Negative)
            - **Balanced Distribution**: 18,393 per class
            """)
        
        st.markdown("---")
        
        # Performance metrics
        st.subheader("📊 Performance Metrics")
        
        metrics_data = {
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
            'Score': [0.7503, 0.7508, 0.7503, 0.7504]
        }
        
        fig = go.Figure(data=[
            go.Bar(x=metrics_data['Metric'], y=metrics_data['Score'],
                   marker_color=['#3498db', '#2ecc71', '#f39c12', '#9b59b6'])
        ])
        fig.update_layout(
            yaxis_range=[0, 1],
            yaxis_title="Score",
            xaxis_title="Metric",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature engineering info
        st.markdown("---")
        st.subheader("🔧 Text Preprocessing Pipeline")
        
        preprocessing_steps = [
            "1. Lowercase conversion",
            "2. URL and email removal (regex)",
            "3. Special character removal",
            "4. Tokenization (NLTK)",
            "5. Stopword removal (English)",
            "6. Short word filtering (>2 chars)",
            "7. TF-IDF vectorization"
        ]
        
        for step in preprocessing_steps:
            st.markdown(f"✓ {step}")
    
    # ========================================================================
    # PAGE 4: ABOUT
    # ========================================================================
    
    elif page == "🎓 About":
        st.title("🎓 About This Project")
        
        st.markdown("""
        ## Twitter Sentiment Analysis System
        
        This project implements a complete machine learning pipeline for
        real-time sentiment analysis of Twitter data.
        
        ### 📌 Key Features
        
        - **Real-time Sentiment Prediction**: Analyze tweets instantly
        - **Batch Processing**: Process multiple tweets at once
        - **High Accuracy**: 75%+ accuracy on real Twitter data
        - **Production Ready**: Deployed on Streamlit for easy access
        - **No Synthetic Data**: Trained exclusively on real Kaggle Twitter data
        
        ### 🎯 Use Cases
        
        - Brand monitoring and reputation management
        - Customer feedback analysis
        - Market sentiment tracking
        - Social media campaign evaluation
        - Real-time trend detection
        
        ### 📊 Dataset Information
        
        - **Source**: Kaggle Twitter Sentiment Dataset
        - **Size**: 61,949 real Twitter samples (after cleaning)
        - **Sentiment Classes**: Positive, Neutral, Negative
        - **Balanced**: 18,393 samples per class
        - **No Synthetic Data**: 100% real tweets
        
        ### 🤖 Machine Learning Model
        
        - **Algorithm**: Logistic Regression
        - **Feature Extraction**: TF-IDF Vectorization
        - **Training Set**: 44,143 samples (80%)
        - **Test Set**: 11,036 samples (20%)
        - **Accuracy**: 75.03%
        - **Precision**: 75.08%
        - **Recall**: 75.03%
        - **F1-Score**: 75.04%
        
        ### 🔧 Technology Stack
        
        - **ML Framework**: scikit-learn
        - **Text Processing**: NLTK
        - **Data Handling**: pandas, numpy
        - **Web Interface**: Streamlit
        - **Visualization**: Plotly
        
        ### 📚 Project Structure
        
        ```
        project/
        ├── dataset.py           # Data loading and balancing
        ├── preprocessing.py     # Text cleaning and tokenization
        ├── feature_engineering.py # TF-IDF vectorization
        ├── model.py            # Sentiment model wrapper
        ├── evaluation.py       # Performance metrics and visualization
        ├── train.py            # Training pipeline
        ├── web_app.py          # Streamlit web interface
        └── sentiment_model.pkl  # Trained model
        ```
        
        ### 📖 How It Works
        
        1. **Input**: User enters or uploads tweets
        2. **Preprocessing**: Text is cleaned (URLs removed, lowercase, etc.)
        3. **Vectorization**: Text converted to numerical features (TF-IDF)
        4. **Prediction**: Logistic Regression model predicts sentiment
        5. **Output**: Sentiment label with confidence score
        
        ### 🎓 Model Training Process
        
        1. Load 61,949 real Twitter samples from Kaggle
        2. Remove 'Irrelevant' class and balance dataset
        3. Preprocess text (lowercase, remove URLs, tokenize, etc.)
        4. Split into 80% training (44,143) and 20% testing (11,036)
        5. Extract TF-IDF features (5,000 features)
        6. Train Logistic Regression model
        7. Evaluate on test set: 75.03% accuracy
        8. Save model for deployment
        
        ### 👥 Author
        
        Sentiment Analysis Team  
        Version: 2.0  
        Date: 2026
        
        ### 📝 License
        
        This project is provided as-is for educational and commercial use.
        """)


if __name__ == "__main__":
    main()

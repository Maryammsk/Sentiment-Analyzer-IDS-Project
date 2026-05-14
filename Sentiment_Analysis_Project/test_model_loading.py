#!/usr/bin/env python3
"""
Test script to verify model loading works correctly
"""

import sys
import os
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent / 'project'))

print("=" * 80)
print("🧪 TESTING MODEL LOADING")
print("=" * 80)

# Test 1: Import project modules
print("\n[TEST 1] Importing project modules...")
try:
    from project.model import SentimentModel
    from project.preprocessing import preprocess_text
    print("✓ Successfully imported project modules")
except Exception as e:
    print(f"✗ Failed to import modules: {e}")
    sys.exit(1)

# Test 2: Load vectorizer
print("\n[TEST 2] Loading TF-IDF vectorizer...")
try:
    import joblib
    vectorizer_path = Path(__file__).parent / 'models' / 'tfidf_vectorizer.pkl'
    vectorizer = joblib.load(str(vectorizer_path))
    print(f"✓ Successfully loaded vectorizer from {vectorizer_path}")
    print(f"  - Feature names: {len(vectorizer.get_feature_names_out())} features")
except Exception as e:
    print(f"✗ Failed to load vectorizer: {e}")
    sys.exit(1)

# Test 3: Load sentiment model
print("\n[TEST 3] Loading sentiment model...")
try:
    model_path = Path(__file__).parent / 'models' / 'best_sentiment_model.pkl'
    model = joblib.load(str(model_path))
    print(f"✓ Successfully loaded model from {model_path}")
    print(f"  - Model type: {type(model).__name__}")
except Exception as e:
    print(f"✗ Failed to load model: {e}")
    sys.exit(1)

# Test 4: Test preprocessing
print("\n[TEST 4] Testing text preprocessing...")
try:
    test_text = "I absolutely love this product! It's amazing! 😊"
    processed = preprocess_text(test_text)
    print(f"✓ Successfully preprocessed text")
    print(f"  - Original: {test_text}")
    print(f"  - Processed: {processed}")
except Exception as e:
    print(f"✗ Failed to preprocess: {e}")
    sys.exit(1)

# Test 5: Test vectorization
print("\n[TEST 5] Testing vectorization...")
try:
    test_texts = [
        "I love this!",
        "This is okay",
        "I hate this!"
    ]
    features = vectorizer.transform(test_texts)
    print(f"✓ Successfully vectorized texts")
    print(f"  - Input texts: {len(test_texts)}")
    print(f"  - Output shape: {features.shape}")
except Exception as e:
    print(f"✗ Failed to vectorize: {e}")
    sys.exit(1)

# Test 6: Test prediction
print("\n[TEST 6] Testing sentiment prediction...")
try:
    test_text = "This product is absolutely fantastic!"
    # Pass raw text directly to model - it handles preprocessing internally
    prediction = model.predict([test_text])
    
    # Map prediction to sentiment
    sentiment_map = {-1: 'NEGATIVE', 0: 'NEUTRAL', 1: 'POSITIVE'}
    predicted_sentiment = sentiment_map.get(prediction[0], 'UNKNOWN')
    
    print(f"✓ Successfully made prediction")
    print(f"  - Input: {test_text}")
    print(f"  - Prediction: {predicted_sentiment}")
    
    # Get confidence if available
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba([test_text])[0]
        print(f"  - Confidence scores:")
        for sentiment, prob in zip(['Negative', 'Neutral', 'Positive'], probabilities):
            print(f"    • {sentiment}: {prob*100:.1f}%")
except Exception as e:
    print(f"✗ Failed to predict: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 7: Test multiple predictions
print("\n[TEST 7] Testing batch predictions...")
try:
    test_samples = [
        "I love this! Best purchase ever! 😊",
        "This is okay, nothing special",
        "Terrible! Worst experience ever! 😞",
        "Amazing product, highly recommended!",
        "Not good, not bad"
    ]
    
    # Pass raw texts to model - it handles preprocessing internally
    predictions = model.predict(test_samples)
    
    results = []
    for text, prediction in zip(test_samples, predictions):
        sentiment_map = {-1: 'NEGATIVE', 0: 'NEUTRAL', 1: 'POSITIVE'}
        results.append({
            'text': text,
            'sentiment': sentiment_map[prediction]
        })
    
    print(f"✓ Successfully made batch predictions")
    for result in results:
        print(f"  - '{result['text'][:40]}...' → {result['sentiment']}")
except Exception as e:
    print(f"✗ Failed to predict: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 80)
print("✅ ALL TESTS PASSED!")
print("=" * 80)
print("\n🚀 Ready to launch Streamlit app!")
print("   Run: streamlit run frontend/app.py")

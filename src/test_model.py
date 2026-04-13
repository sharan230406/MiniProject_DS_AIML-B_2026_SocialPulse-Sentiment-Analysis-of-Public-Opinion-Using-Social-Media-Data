"""
Test script for sentiment analysis model
"""
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import SentimentModel
from sklearn.model_selection import train_test_split

print("=" * 60)
print("TESTING SENTIMENT MODEL")
print("=" * 60)

# Create a larger test dataset (1000 samples)
np.random.seed(42)
n_samples = 1000

# Create sample data
positive_texts = [
    "good", "great", "awesome", "amazing", "love", "happy", "excellent", 
    "wonderful", "fantastic", "best", "nice", "cool", "perfect", "beautiful"
]

negative_texts = [
    "bad", "terrible", "awful", "hate", "sad", "horrible", "disappointed", 
    "worst", "useless", "poor", "waste", "boring", "stupid", "annoying"
]

# Generate texts
texts = []
targets = []

for i in range(n_samples):
    if i < n_samples // 2:
        # Positive
        word = np.random.choice(positive_texts)
        texts.append(f"This is {word} and I really like it")
        targets.append(1)
    else:
        # Negative
        word = np.random.choice(negative_texts)
        texts.append(f"This is {word} and I really hate it")
        targets.append(0)

# Create dataframe
df = pd.DataFrame({
    'processed_text': texts,
    'target_binary': targets,
    'text_length': [len(t) for t in texts],
    'word_count': [len(t.split()) for t in texts],
    'capital_count': [0] * n_samples,
    'exclamation_count': [0] * n_samples,
    'question_count': [0] * n_samples,
    'emoji_count': [0] * n_samples,
    'uppercase_word_count': [0] * n_samples,
    'elongated_count': [0] * n_samples,
    'sentiment_intensity': [0.5 if t == 1 else -0.5 for t in targets],
    'text_complexity': [0.7] * n_samples,
    'avg_word_length': [4.0] * n_samples
})

print(f"Created dataset with {len(df)} samples")
print(f"Positive samples: {sum(df['target_binary'] == 1)}")
print(f"Negative samples: {sum(df['target_binary'] == 0)}")

# Initialize model
model = SentimentModel()

# Prepare features (with lower min_df to avoid pruning)
model.tfidf = None  # Reset
model.tfidf = TfidfVectorizer(
    max_features=1000,
    ngram_range=(1, 2),
    min_df=1,  # Lower min_df to include all terms
    max_df=1.0,
    sublinear_tf=True
)

# Prepare features
X = model.tfidf.fit_transform(df['processed_text'])
y = df['target_binary'].values

print(f"\nFeature matrix shape: {X.shape}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# Test model
print("\n" + "=" * 60)
print("TRAINING MODELS")
print("=" * 60)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Train simple model
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train, y_train)

# Evaluate
y_pred = lr_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n✅ Logistic Regression Accuracy: {accuracy:.4f}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

print("\n" + "=" * 60)
print("✅ Test completed successfully!")
print("=" * 60)
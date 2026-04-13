"""
Create processed data from raw dataset
Run this file to generate processed data for modeling
"""

import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append('src')

from preprocessing import TextPreprocessor

print("=" * 60)
print("CREATING PROCESSED DATASET")
print("=" * 60)

# Create processed_data folder if it doesn't exist
os.makedirs('dataset/processed_data', exist_ok=True)

# Step 1: Load raw data
print("\n[1/4] Loading raw dataset...")

# Check if raw data exists
raw_file = 'dataset/raw_data/training.1600000.processed.noemoticon.csv'

if not os.path.exists(raw_file):
    # Try different locations
    alternatives = [
        'dataset/training.1600000.processed.noemoticon.csv',
        'training.1600000.processed.noemoticon.csv'
    ]
    
    for alt in alternatives:
        if os.path.exists(alt):
            raw_file = alt
            break
    else:
        print(f"Error: Raw dataset not found!")
        print("Please make sure the dataset is in one of these locations:")
        print("  - dataset/raw_data/training.1600000.processed.noemoticon.csv")
        print("  - dataset/training.1600000.processed.noemoticon.csv")
        print(f"Current directory: {os.getcwd()}")
        print(f"Files in dataset: {os.listdir('dataset') if os.path.exists('dataset') else 'dataset folder not found'}")
        sys.exit(1)

print(f"Found raw data at: {raw_file}")

# Load the dataset
df = pd.read_csv(raw_file, 
                 encoding='latin-1',
                 names=['target', 'ids', 'date', 'flag', 'user', 'text'])

print(f"✅ Loaded {len(df):,} tweets")

# Step 2: Take a sample for faster processing
print("\n[2/4] Taking a balanced sample...")

# Take 50,000 tweets (25,000 positive, 25,000 negative)
positive_sample = df[df['target'] == 4].sample(25000, random_state=42)
negative_sample = df[df['target'] == 0].sample(25000, random_state=42)

df_sample = pd.concat([positive_sample, negative_sample]).reset_index(drop=True)

print(f"✅ Sample size: {len(df_sample):,} tweets")
print(f"   Positive: {len(df_sample[df_sample['target'] == 4]):,}")
print(f"   Negative: {len(df_sample[df_sample['target'] == 0]):,}")

# Step 3: Preprocess text
print("\n[3/4] Preprocessing text...")

preprocessor = TextPreprocessor()

# Apply preprocessing
print("   Cleaning text...")
df_sample['processed_text'] = df_sample['text'].apply(preprocessor.clean_text)

print("   Removing empty texts...")
df_sample = df_sample[df_sample['processed_text'] != '']

print("   Extracting features...")
df_sample = preprocessor.extract_features(df_sample)

print("   Converting target to binary...")
df_sample['target_binary'] = df_sample['target'].map({0: 0, 4: 1})

print(f"✅ Preprocessing complete")
print(f"   Final dataset size: {len(df_sample):,} tweets")

# Step 4: Save processed data
print("\n[4/4] Saving processed data...")

# Save full processed data
processed_file = 'dataset/processed_data/processed_tweets_full.csv'
df_sample.to_csv(processed_file, index=False)
print(f"✅ Saved to: {processed_file}")

# Save model-ready data (only needed columns)
model_columns = ['target_binary', 'sentiment', 'processed_text', 'text_length', 
                 'word_count', 'capital_count', 'exclamation_count', 
                 'question_count', 'emoji_count', 'uppercase_word_count', 
                 'elongated_count', 'sentiment_intensity', 'text_complexity', 
                 'avg_word_length']

# Add sentiment column if not exists
if 'sentiment' not in df_sample.columns:
    df_sample['sentiment'] = df_sample['target'].map({0: 'negative', 4: 'positive'})

df_model = df_sample[model_columns]
model_file = 'dataset/processed_data/processed_tweets_model.csv'
df_model.to_csv(model_file, index=False)
print(f"✅ Saved model-ready data to: {model_file}")

# Display summary
print("\n" + "=" * 60)
print("PROCESSED DATA SUMMARY")
print("=" * 60)
print(f"Total tweets processed: {len(df_sample):,}")
print(f"Columns in processed data: {len(df_sample.columns)}")
print(f"Columns: {df_sample.columns.tolist()[:10]}...")
print(f"\nSample of processed text:")
print(df_sample[['text', 'processed_text']].head(3))
print(f"\nFeature statistics:")
print(df_sample[model_columns[2:]].describe())

print("\n" + "=" * 60)
print("✅ PROCESSED DATA CREATED SUCCESSFULLY!")
print("=" * 60)
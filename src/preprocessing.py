"""
preprocessing.py - Text Preprocessing Module
Handles all text cleaning, tokenization, and feature engineering
"""

import pandas as pd
import numpy as np
import re
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import emoji
from bs4 import BeautifulSoup
import contractions

# Download required NLTK data
def download_nltk_data():
    """Download all required NLTK datasets"""
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
        nltk.download('punkt_tab')
        nltk.download('stopwords')
        nltk.download('wordnet')
        nltk.download('averaged_perceptron_tagger')
        nltk.download('omw-1.4')

download_nltk_data()


class TextPreprocessor:
    """Advanced text preprocessing class for social media data"""
    
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self._add_custom_stopwords()
    
    def _add_custom_stopwords(self):
        """Add custom stopwords for social media"""
        custom_stopwords = {
            'rt', 'retweet', 'amp', 'http', 'https', 'im', 'ive',
            'would', 'could', 'should', 'u', 'ur', 'u r', 'get', 'got',
            'like', 'just', 'know', 'see', 'really', 'well', 'think'
        }
        self.stop_words.update(custom_stopwords)
    
    def clean_text(self, text):
        """Clean text by removing noise and normalizing"""
        if pd.isna(text):
            return ""
        
        text = str(text)
        text = text.lower()
        text = contractions.fix(text)
        text = BeautifulSoup(text, 'html.parser').get_text()
        text = emoji.demojize(text, delimiters=(" ", " "))
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#', '', text)
        text = re.sub(r'\d+', '', text)
        text = text.translate(str.maketrans('', '', string.punctuation))
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize(self, text):
        """Tokenize text into words"""
        return word_tokenize(text)
    
    def remove_stopwords(self, tokens):
        """Remove stopwords from token list"""
        return [token for token in tokens if token not in self.stop_words]
    
    def lemmatize(self, tokens):
        """Lemmatize tokens"""
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def process(self, text):
        """Complete preprocessing pipeline"""
        cleaned = self.clean_text(text)
        tokens = self.tokenize(cleaned)
        tokens_no_stop = self.remove_stopwords(tokens)
        tokens_lemmatized = self.lemmatize(tokens_no_stop)
        return ' '.join(tokens_lemmatized)
    
    def extract_features(self, df):
        """Extract additional features from text"""
        df = df.copy()
        
        # Text length
        df['text_length'] = df['processed_text'].str.len()
        
        # Word count
        df['word_count'] = df['processed_text'].str.split().str.len()
        
        # Capital letters count
        df['capital_count'] = df['text'].apply(
            lambda x: sum(1 for c in str(x) if c.isupper())
        )
        
        # Exclamation and question marks
        df['exclamation_count'] = df['text'].apply(lambda x: str(x).count('!'))
        df['question_count'] = df['text'].apply(lambda x: str(x).count('?'))
        
        # Emoji count
        df['emoji_count'] = df['text'].apply(
            lambda x: len(emoji.emoji_list(str(x)))
        )
        
        # Uppercase words count
        df['uppercase_word_count'] = df['text'].apply(
            lambda x: sum(1 for word in str(x).split() 
                         if word.isupper() and len(word) > 1)
        )
        
        # Elongated words count
        def count_elongated(text):
            return len(re.findall(r'(.)\1{2,}', str(text)))
        
        df['elongated_count'] = df['text'].apply(count_elongated)
        
        # Sentiment intensity
        positive_words = {'good', 'great', 'awesome', 'amazing', 'love', 
                         'happy', 'excellent', 'wonderful', 'fantastic', 'best'}
        negative_words = {'bad', 'terrible', 'awful', 'hate', 'sad', 
                         'horrible', 'disappointed', 'worst', 'useless', 'worst'}
        
        def get_intensity(text):
            text = str(text).lower()
            pos = sum(1 for w in positive_words if w in text)
            neg = sum(1 for w in negative_words if w in text)
            if pos + neg > 0:
                return (pos - neg) / (pos + neg + 1)
            return 0
        
        df['sentiment_intensity'] = df['processed_text'].apply(get_intensity)
        
        # Text complexity
        def text_complexity(text):
            words = str(text).split()
            if len(words) > 0:
                return len(set(words)) / len(words)
            return 0
        
        df['text_complexity'] = df['processed_text'].apply(text_complexity)
        
        # Average word length
        def avg_word_len(text):
            words = str(text).split()
            if len(words) > 0:
                return np.mean([len(w) for w in words])
            return 0
        
        df['avg_word_length'] = df['processed_text'].apply(avg_word_len)
        
        return df


def load_and_preprocess(filepath, sample_size=None):
    """Load dataset and apply preprocessing"""
    # Load data
    df = pd.read_csv(filepath, encoding='latin-1',
                     names=['target', 'ids', 'date', 'flag', 'user', 'text'])
    
    # Convert target
    df['sentiment'] = df['target'].map({0: 'negative', 4: 'positive'})
    df['target_binary'] = df['target'].map({0: 0, 4: 1})
    
    # Take sample if specified
    if sample_size:
        positive = df[df['target'] == 4].sample(sample_size//2, random_state=42)
        negative = df[df['target'] == 0].sample(sample_size//2, random_state=42)
        df = pd.concat([positive, negative]).reset_index(drop=True)
    
    # Preprocess text
    preprocessor = TextPreprocessor()
    df['processed_text'] = df['text'].apply(preprocessor.process)
    
    # Remove empty texts
    df = df[df['processed_text'] != '']
    
    # Extract features
    df = preprocessor.extract_features(df)
    
    return df, preprocessor


if __name__ == "__main__":
    # Test the module
    df, preprocessor = load_and_preprocess('../dataset/training.1600000.processed.noemoticon.csv', 
                                           sample_size=10000)
    print(f"Preprocessed {len(df)} tweets")
    print(f"Columns: {df.columns.tolist()}")
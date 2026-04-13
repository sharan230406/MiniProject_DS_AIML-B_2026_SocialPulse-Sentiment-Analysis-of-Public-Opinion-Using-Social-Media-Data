import joblib
import os
import pandas as pd
from scipy.sparse import hstack
from preprocessing import TextPreprocessor

MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'outputs', 'models'))
BEST_MODEL_PATH = os.path.join(MODELS_DIR, 'best_model.pkl')
TFIDF_PATH = os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl')

class MLService:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.preprocessor = TextPreprocessor()
        self.load_models()

    def load_models(self):
        try:
            if os.path.exists(BEST_MODEL_PATH):
                self.model = joblib.load(BEST_MODEL_PATH)
            if os.path.exists(TFIDF_PATH):
                self.vectorizer = joblib.load(TFIDF_PATH)
            print("Models loaded successfully (if present in paths).")
        except Exception as e:
            print(f"Error loading models: {e}")

    def predict(self, text: str):
        if not self.model or not self.vectorizer:
            # Fallback if no model exists just for demo purposes
            return {"prediction": "neutral", "confidence": 0.0, "error": "Models not found in outputs/models/"}
        
        # Preprocess text
        processed = self.preprocessor.process(text)
        
        if not processed:
             return {"prediction": "neutral", "confidence": 0.0}

        # Extract 11 extra features
        df_single = pd.DataFrame([{'text': text, 'processed_text': processed}])
        df_single = self.preprocessor.extract_features(df_single)
        feature_cols = ['text_length', 'word_count', 'capital_count', 
                        'exclamation_count', 'question_count', 'emoji_count',
                        'uppercase_word_count', 'elongated_count',
                        'sentiment_intensity', 'text_complexity', 'avg_word_length']
        extra_features = df_single[feature_cols].values

        X_tfidf = self.vectorizer.transform([processed])
        features = hstack([X_tfidf, extra_features])
        
        pred = self.model.predict(features)[0]
        # target_binary uses 1 for positive, 0 for negative
        sentiment = 'positive' if pred == 1 else 'negative'
        
        try:
             proba = self.model.predict_proba(features)[0]
             confidence = max(proba)
        except:
             confidence = 1.0

        return {"prediction": sentiment, "confidence": float(confidence)}

    def batch_predict(self, df: pd.DataFrame):
        # Apply preprocessing first
        df['processed_text'] = df['text'].astype(str).apply(self.preprocessor.process)
        df = self.preprocessor.extract_features(df)
        
        valid_df = df[df['processed_text'] != '']
        
        # Fallback if no models are available (e.g. not trained yet)
        if not self.model or not self.vectorizer:
            print("Models not found, using fallback neutral predictions.")
            df['prediction'] = 'neutral'
            df['confidence'] = 0.0
            return df
        
        if len(valid_df) == 0:
            df['prediction'] = 'neutral'
            df['confidence'] = 0.0
            return df
            
        feature_cols = ['text_length', 'word_count', 'capital_count', 
                        'exclamation_count', 'question_count', 'emoji_count',
                        'uppercase_word_count', 'elongated_count',
                        'sentiment_intensity', 'text_complexity', 'avg_word_length']
        extra_features = valid_df[feature_cols].values

        X_tfidf = self.vectorizer.transform(valid_df['processed_text'])
        features = hstack([X_tfidf, extra_features])
        preds = self.model.predict(features)
        
        sentiments = ['positive' if p == 1 else 'negative' for p in preds]
        
        try:
            probas = self.model.predict_proba(features)
            confidences = [float(max(p)) for p in probas]
        except:
            confidences = [1.0] * len(preds)

        valid_df_copy = valid_df.copy()
        valid_df_copy['prediction'] = sentiments
        valid_df_copy['confidence'] = confidences
        
        # Merge back
        df = df.join(valid_df_copy[['prediction', 'confidence']])
        df['prediction'] = df['prediction'].fillna('neutral')
        df['confidence'] = df['confidence'].fillna(0.0)
        return df

ml_service = MLService()

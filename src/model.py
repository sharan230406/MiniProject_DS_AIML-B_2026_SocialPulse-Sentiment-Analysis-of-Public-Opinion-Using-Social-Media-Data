"""
model.py - Machine Learning Model Module
Handles model training, evaluation, and prediction
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, confusion_matrix, 
                            classification_report)
import xgboost as xgb
import lightgbm as lgb
from scipy.sparse import hstack
import joblib
import os


class SentimentModel:
    """Class for sentiment classification models"""
    
    def __init__(self, output_dir='../outputs'):
        self.output_dir = output_dir
        self._create_directories()
        self.models = {}
        self.tfidf = None
        self.best_model = None
    
    def _create_directories(self):
        """Create output directories"""
        os.makedirs(f'{self.output_dir}/models', exist_ok=True)
        os.makedirs(f'{self.output_dir}/results', exist_ok=True)
    
    def prepare_features(self, df, text_column='processed_text', 
                        feature_columns=None, fit_vectorizer=True):
        """
        Prepare TF-IDF features and combine with numerical features
        """
        # TF-IDF features
        if fit_vectorizer:
            self.tfidf = TfidfVectorizer(
                max_features=15000,
                ngram_range=(1, 3),
                min_df=2,
                max_df=0.8,
                sublinear_tf=True,
                strip_accents='unicode',
                analyzer='word'
            )
            X_tfidf = self.tfidf.fit_transform(df[text_column])
        else:
            X_tfidf = self.tfidf.transform(df[text_column])
        
        # Numerical features
        if feature_columns is None:
            feature_columns = ['text_length', 'word_count', 'capital_count', 
                              'exclamation_count', 'question_count', 'emoji_count',
                              'uppercase_word_count', 'elongated_count',
                              'sentiment_intensity', 'text_complexity', 'avg_word_length']
        
        X_features = df[feature_columns].values
        
        # Combine features
        X_combined = hstack([X_tfidf, X_features])
        
        # Target
        y = df['target_binary'].values
        
        return X_combined, y
    
    def train_logistic_regression(self, X_train, y_train):
        """Train Logistic Regression model"""
        print("=" * 60)
        print("Training Logistic Regression...")
        print("=" * 60)
        
        model = LogisticRegression(
            max_iter=1000,
            C=1.0,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        self.models['logistic_regression'] = model
        
        return model
    
    def train_xgboost(self, X_train, y_train):
        """Train XGBoost model"""
        print("=" * 60)
        print("Training XGBoost...")
        print("=" * 60)
        
        model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method='hist',
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        model.fit(X_train, y_train)
        self.models['xgboost'] = model
        
        return model
    
    def train_random_forest(self, X_train, y_train):
        """Train Random Forest model"""
        print("=" * 60)
        print("Training Random Forest...")
        print("=" * 60)
        
        model = RandomForestClassifier(
            n_estimators=150,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        self.models['random_forest'] = model
        
        return model
    
    def train_lightgbm(self, X_train, y_train):
        """Train LightGBM model"""
        print("=" * 60)
        print("Training LightGBM...")
        print("=" * 60)
        
        model = lgb.LGBMClassifier(
            n_estimators=300,
            max_depth=10,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        model.fit(X_train, y_train)
        self.models['lightgbm'] = model
        
        return model
    
    def create_ensemble(self):
        """Create ensemble model from trained models"""
        print("=" * 60)
        print("Creating Ensemble Model...")
        print("=" * 60)
        
        # Get all trained models
        estimators = []
        weights = []
        
        if 'logistic_regression' in self.models:
            estimators.append(('lr', self.models['logistic_regression']))
            weights.append(1)
        
        if 'xgboost' in self.models:
            estimators.append(('xgb', self.models['xgboost']))
            weights.append(2)
        
        if 'random_forest' in self.models:
            estimators.append(('rf', self.models['random_forest']))
            weights.append(1)
        
        if 'lightgbm' in self.models:
            estimators.append(('lgb', self.models['lightgbm']))
            weights.append(2)
        
        ensemble = VotingClassifier(
            estimators=estimators,
            voting='soft',
            weights=weights
        )
        
        self.models['ensemble'] = ensemble
        return ensemble
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate model performance"""
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'model': model_name,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'auc_roc': roc_auc_score(y_test, y_pred_proba)
        }
        
        return metrics, y_pred, y_pred_proba
    
    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        """
        Train all models and evaluate
        """
        results = []
        
        # Train and evaluate each model
        models_to_train = [
            ('logistic_regression', self.train_logistic_regression),
            ('xgboost', self.train_xgboost),
            ('random_forest', self.train_random_forest),
            ('lightgbm', self.train_lightgbm)
        ]
        
        for name, train_func in models_to_train:
            try:
                model = train_func(X_train, y_train)
                metrics, _, _ = self.evaluate_model(model, X_test, y_test, name)
                results.append(metrics)
                print(f"{name} - Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1_score']:.4f}")
            except Exception as e:
                print(f"Error training {name}: {e}")
        
        # Create and evaluate ensemble
        ensemble = self.create_ensemble()
        ensemble.fit(X_train, y_train)
        metrics, _, _ = self.evaluate_model(ensemble, X_test, y_test, 'ensemble')
        results.append(metrics)
        print(f"ensemble - Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1_score']:.4f}")
        
        # Find best model
        results_df = pd.DataFrame(results)
        best_idx = results_df['f1_score'].idxmax()
        self.best_model = self.models[results_df.loc[best_idx, 'model']]
        
        print("\n" + "=" * 60)
        print("BEST MODEL:", results_df.loc[best_idx, 'model'])
        print(f"Best Accuracy: {results_df.loc[best_idx, 'accuracy']:.4f}")
        print(f"Best F1-Score: {results_df.loc[best_idx, 'f1_score']:.4f}")
        print("=" * 60)
        
        # Save results
        results_df.to_csv(f'{self.output_dir}/results/model_performance.csv', index=False)
        
        return results_df
    
    def save_models(self):
        """Save trained models and vectorizer"""
        for name, model in self.models.items():
            joblib.dump(model, f'{self.output_dir}/models/{name}.pkl')
        
        if self.tfidf:
            joblib.dump(self.tfidf, f'{self.output_dir}/models/tfidf_vectorizer.pkl')
        
        if self.best_model:
            joblib.dump(self.best_model, f'{self.output_dir}/models/best_model.pkl')
        
        print(f"\n✅ Models saved to: {self.output_dir}/models/")
    
    def load_model(self, model_path):
        """Load a saved model"""
        return joblib.load(model_path)
    
    def predict(self, text, model=None):
        """
        Predict sentiment for new text
        """
        if model is None:
            model = self.best_model
        
        # Preprocess text
        from preprocessing import TextPreprocessor
        preprocessor = TextPreprocessor()
        processed = preprocessor.process(text)
        
        # Create feature vector
        X = self.tfidf.transform([processed])
        
        # Predict
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0]
        
        sentiment = "Positive" if pred == 1 else "Negative"
        confidence = proba[1] if pred == 1 else proba[0]
        
        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'prediction': pred,
            'probabilities': {'negative': proba[0], 'positive': proba[1]}
        }


if __name__ == "__main__":
    # Test the module
    df = pd.read_csv('../dataset/processed_data/processed_tweets_model.csv')
    
    model = SentimentModel()
    X, y = model.prepare_features(df)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    results = model.train_and_evaluate(X_train, X_test, y_train, y_test)
    model.save_models()
    
    # Test prediction
    test_text = "I love this movie! It's amazing and wonderful"
    prediction = model.predict(test_text)
    print(f"\nTest Prediction:")
    print(f"Text: {test_text}")
    print(f"Sentiment: {prediction['sentiment']} (Confidence: {prediction['confidence']:.2%})")
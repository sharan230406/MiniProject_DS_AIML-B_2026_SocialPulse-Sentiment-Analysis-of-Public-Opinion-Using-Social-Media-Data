"""
analysis.py - Data Analysis and Visualization Module
Handles EDA, visualizations, and statistical analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import plotly.express as px
import plotly.graph_objects as go
import os


class SentimentAnalyzer:
    """Class for sentiment analysis and visualization"""
    
    def __init__(self, df, output_dir='../outputs'):
        self.df = df
        self.output_dir = output_dir
        self._create_directories()
    
    def _create_directories(self):
        """Create output directories"""
        os.makedirs(f'{self.output_dir}/graphs', exist_ok=True)
        os.makedirs(f'{self.output_dir}/results', exist_ok=True)
    
    def plot_sentiment_distribution(self):
        """Plot sentiment distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        colors = ['#ff6b6b', '#4ecdc4']
        
        # Pie chart
        self.df['sentiment'].value_counts().plot(
            kind='pie', autopct='%1.1f%%', colors=colors, ax=axes[0]
        )
        axes[0].set_title('Sentiment Distribution', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('')
        
        # Bar chart
        sns.countplot(data=self.df, x='sentiment', palette=colors, ax=axes[1])
        axes[1].set_title('Sentiment Count', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Sentiment')
        axes[1].set_ylabel('Count')
        
        # Add value labels
        for i, v in enumerate(self.df['sentiment'].value_counts().values):
            axes[1].text(i, v + 100, str(v), ha='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/graphs/sentiment_distribution.png', 
                    dpi=100, bbox_inches='tight')
        plt.show()
    
    def plot_wordclouds(self):
        """Generate word clouds for positive and negative tweets"""
        positive_text = ' '.join(
            self.df[self.df['sentiment'] == 'positive']['processed_text'].values[:5000]
        )
        negative_text = ' '.join(
            self.df[self.df['sentiment'] == 'negative']['processed_text'].values[:5000]
        )
        
        fig, axes = plt.subplots(1, 2, figsize=(20, 10))
        
        # Positive word cloud
        wordcloud_pos = WordCloud(width=800, height=400, 
                                  background_color='white', 
                                  colormap='Greens', 
                                  max_words=100).generate(positive_text)
        axes[0].imshow(wordcloud_pos, interpolation='bilinear')
        axes[0].axis('off')
        axes[0].set_title('Positive Tweets Word Cloud', fontsize=16, fontweight='bold')
        
        # Negative word cloud
        wordcloud_neg = WordCloud(width=800, height=400, 
                                  background_color='white', 
                                  colormap='Reds', 
                                  max_words=100).generate(negative_text)
        axes[1].imshow(wordcloud_neg, interpolation='bilinear')
        axes[1].axis('off')
        axes[1].set_title('Negative Tweets Word Cloud', fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/graphs/wordcloud_comparison.png', 
                    dpi=100, bbox_inches='tight')
        plt.show()
    
    def plot_correlation_heatmap(self):
        """Plot correlation heatmap for numerical features"""
        numerical_cols = ['text_length', 'word_count', 'capital_count', 
                         'exclamation_count', 'question_count', 'emoji_count', 
                         'uppercase_word_count', 'elongated_count', 
                         'sentiment_intensity', 'text_complexity', 'avg_word_length']
        
        correlation_matrix = self.df[numerical_cols].corr()
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', 
                    center=0, fmt='.2f', square=True, linewidths=1)
        plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/graphs/correlation_heatmap.png', 
                    dpi=100, bbox_inches='tight')
        plt.show()
    
    def plot_text_length_distribution(self):
        """Plot text length distribution by sentiment"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        colors = ['#ff6b6b', '#4ecdc4']
        
        # Box plot
        sns.boxplot(data=self.df, x='sentiment', y='text_length', 
                    palette=colors, ax=axes[0])
        axes[0].set_title('Text Length Distribution by Sentiment', 
                         fontsize=14, fontweight='bold')
        
        # Histogram
        for sentiment, color in zip(['positive', 'negative'], colors):
            subset = self.df[self.df['sentiment'] == sentiment]
            axes[1].hist(subset['text_length'], bins=50, alpha=0.6, 
                        label=sentiment, color=color)
        axes[1].set_title('Text Length Histogram', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Text Length')
        axes[1].set_ylabel('Frequency')
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/graphs/text_length_analysis.png', 
                    dpi=100, bbox_inches='tight')
        plt.show()
    
    def generate_report(self):
        """Generate summary statistics report"""
        report = {
            'total_tweets': len(self.df),
            'positive_tweets': len(self.df[self.df['sentiment'] == 'positive']),
            'negative_tweets': len(self.df[self.df['sentiment'] == 'negative']),
            'positive_percentage': len(self.df[self.df['sentiment'] == 'positive']) / len(self.df) * 100,
            'negative_percentage': len(self.df[self.df['sentiment'] == 'negative']) / len(self.df) * 100,
            'avg_tweet_length': self.df['text_length'].mean(),
            'avg_word_count': self.df['word_count'].mean(),
            'avg_sentiment_intensity': self.df['sentiment_intensity'].mean()
        }
        
        report_df = pd.DataFrame([report])
        report_df.to_csv(f'{self.output_dir}/results/data_report.csv', index=False)
        
        print("=" * 60)
        print("DATA ANALYSIS REPORT")
        print("=" * 60)
        for key, value in report.items():
            print(f"{key}: {value:.2f}" if isinstance(value, float) else f"{key}: {value}")
        
        return report_df
    
    def run_all_visualizations(self):
        """Run all visualizations"""
        print("Generating sentiment distribution...")
        self.plot_sentiment_distribution()
        
        print("Generating word clouds...")
        self.plot_wordclouds()
        
        print("Generating correlation heatmap...")
        self.plot_correlation_heatmap()
        
        print("Generating text length analysis...")
        self.plot_text_length_distribution()
        
        print("Generating report...")
        self.generate_report()
        
        print("\n✅ All visualizations completed!")
        print(f"Graphs saved to: {self.output_dir}/graphs/")
        print(f"Results saved to: {self.output_dir}/results/")


if __name__ == "__main__":
    # Test the module
    df = pd.read_csv('../dataset/processed_data/processed_tweets_model.csv')
    analyzer = SentimentAnalyzer(df)
    analyzer.run_all_visualizations()
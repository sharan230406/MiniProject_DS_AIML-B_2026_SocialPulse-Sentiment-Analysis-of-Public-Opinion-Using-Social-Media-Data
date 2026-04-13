import pandas as pd
import sys
sys.path.append('src')

from analysis import SentimentAnalyzer

# Create a small test dataframe
df = pd.DataFrame({
    'sentiment': ['positive', 'negative', 'positive', 'negative'],
    'processed_text': ['good great awesome', 'bad terrible awful', 'love happy', 'hate sad'],
    'text_length': [20, 18, 12, 10],
    'word_count': [3, 3, 2, 2]
})

analyzer = SentimentAnalyzer(df)
analyzer.plot_sentiment_distribution()
print("Analysis test passed!")
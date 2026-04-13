import sys
import os

# Ensure the parent directory is in sys.path so we can import src.preprocessing
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from src.preprocessing import TextPreprocessor

__all__ = ['TextPreprocessor']

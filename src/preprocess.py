"""
preprocess.py — Clean and prepare text data for the title generator.

Rivira Tech | https://riviratech.com/
"""

import re
import string
import nltk
import pandas as pd

# Download required NLTK data (runs once)
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)

from nltk.corpus import stopwords

STOP_WORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """
    Clean a single piece of text:
    - Lowercase everything
    - Remove punctuation
    - Remove numbers
    - Remove extra whitespace
    - Remove stop words (common words like 'the', 'is', 'at')

    Example:
        Input:  "Scientists at MIT discovered a NEW species!!!"
        Output: "scientists mit discovered new species"
    """
    if not isinstance(text, str):
        return ""

    # Step 1: Lowercase
    text = text.lower()

    # Step 2: Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Step 3: Remove numbers
    text = re.sub(r"\d+", "", text)

    # Step 4: Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Step 5: Remove stop words
    words = text.split()
    words = [w for w in words if w not in STOP_WORDS and len(w) > 2]

    return " ".join(words)


def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Load the CSV dataset and clean both text and title columns.

    The CSV must have 'text' and 'title' columns.

    Returns a pandas DataFrame with cleaned columns added.
    """
    df = pd.read_csv(filepath)

    # Check required columns exist
    required = {"text", "title"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required}. Found: {set(df.columns)}")

    # Remove rows where text or title is empty
    df = df.dropna(subset=["text", "title"])
    df = df[df["text"].str.strip() != ""]
    df = df[df["title"].str.strip() != ""]
    df = df.reset_index(drop=True)

    # Add cleaned versions
    df["clean_text"] = df["text"].apply(clean_text)
    df["clean_title"] = df["title"].apply(clean_text)

    print(f"Dataset loaded: {len(df)} articles")
    return df


def get_top_keywords(text: str, n: int = 10) -> list:
    """
    Extract the top N most important words from a text.
    This is a simple frequency-based approach.

    Example:
        Input:  "scientists discovered deep sea fish pacific ocean trench"
        Output: ["scientists", "discovered", "sea", "fish", "pacific"]
    """
    words = clean_text(text).split()
    freq = {}
    for word in words:
        freq[word] = freq.get(word, 0) + 1
    sorted_words = sorted(freq, key=freq.get, reverse=True)
    return sorted_words[:n]


if __name__ == "__main__":
    # Quick test — run: python src/preprocess.py
    sample = "Scientists at MIT discovered a NEW species of deep-sea fish in the Pacific Ocean trench!!!"
    print("Original:", sample)
    print("Cleaned: ", clean_text(sample))
    print("Keywords:", get_top_keywords(sample, n=5))

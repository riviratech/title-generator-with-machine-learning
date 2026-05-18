"""
model.py — Machine Learning model for title generation.

Two approaches:
  1. BasicTitleGenerator  — TF-IDF + cosine similarity (simple, fast, no GPU)
  2. AdvancedTitleGenerator — T5 transformer (smarter, needs more memory)

Rivira Tech | https://riviratech.com/
"""

import os
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class BasicTitleGenerator:
    """
    A simple title generator using TF-IDF + cosine similarity.

    How it works:
    1. Convert all training article texts to TF-IDF vectors (numbers)
    2. Convert the input text to a TF-IDF vector
    3. Find the most similar training article
    4. Return its title (modified slightly)

    This is like a "smart search" — it finds the most similar article
    in our training set and uses its title as a starting point.

    Best for: Learning, quick demos, limited resources.
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=5000,    # Use top 5000 words only
            ngram_range=(1, 2),   # Single words AND two-word phrases
            min_df=1,             # Include words that appear at least once
        )
        self.train_vectors = None
        self.train_titles = []
        self.train_texts = []
        self.is_trained = False

    def train(self, texts: list, titles: list):
        """
        Train the model on a list of (text, title) pairs.

        Args:
            texts:  List of article body strings
            titles: List of corresponding title strings
        """
        print("Training BasicTitleGenerator...")
        print(f"  Training samples: {len(texts)}")

        self.train_texts = texts
        self.train_titles = titles

        # Convert texts to TF-IDF numerical vectors
        self.train_vectors = self.vectorizer.fit_transform(texts)

        self.is_trained = True
        print("  Training complete!")

    def generate(self, text: str, top_k: int = 3) -> list:
        """
        Generate title suggestions for the given text.

        Args:
            text:  The article text to generate a title for
            top_k: Number of title suggestions to return

        Returns:
            List of (title, similarity_score) tuples, best first
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        # Convert input text to TF-IDF vector
        input_vector = self.vectorizer.transform([text])

        # Calculate similarity between input and all training texts
        similarities = cosine_similarity(input_vector, self.train_vectors).flatten()

        # Get top_k most similar article indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            title = self.train_titles[idx]
            score = round(float(similarities[idx]), 4)
            results.append((title, score))

        return results

    def save(self, path: str = "title_model.pkl"):
        """Save the trained model to a file."""
        model_data = {
            "vectorizer": self.vectorizer,
            "train_vectors": self.train_vectors,
            "train_titles": self.train_titles,
            "train_texts": self.train_texts,
        }
        joblib.dump(model_data, path)
        print(f"Model saved to: {path}")

    def load(self, path: str = "title_model.pkl"):
        """Load a previously saved model from a file."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        model_data = joblib.load(path)
        self.vectorizer = model_data["vectorizer"]
        self.train_vectors = model_data["train_vectors"]
        self.train_titles = model_data["train_titles"]
        self.train_texts = model_data["train_texts"]
        self.is_trained = True
        print(f"Model loaded from: {path}")


class AdvancedTitleGenerator:
    """
    An advanced title generator using the T5 transformer model from HuggingFace.

    How it works:
    1. T5 is a pre-trained language model trained on massive text data
    2. We fine-tune it on our (article, title) dataset
    3. It generates completely new titles, not just matching from training data

    This produces much more natural and creative titles.

    Best for: Production use, when you have GPU or don't mind slower CPU inference.

    NOTE: First run downloads ~900MB model from HuggingFace. Requires internet.
    """

    def __init__(self, model_name: str = "t5-small"):
        """
        Args:
            model_name: HuggingFace model to use.
                'T5-small' = fastest, least accurate (~240MB)
                't5-base'  = balanced (~900MB)
                't5-large' = most accurate, needs GPU (~3GB)
        """
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.is_loaded = False

    def load_model(self):
        """Load the T5 model and tokenizer. Downloads on first use."""
        try:
            from transformers import T5ForConditionalGeneration, T5Tokenizer
            print(f"Loading {self.model_name} model (first time downloads ~240MB)...")
            self.tokenizer = T5Tokenizer.from_pretrained(self.model_name)
            self.model = T5ForConditionalGeneration.from_pretrained(self.model_name)
            self.is_loaded = True
            print("Model loaded successfully!")
        except ImportError:
            raise ImportError(
                "transformers library not found. Install it with: pip install transformers torch"
            )

    def generate(self, text: str, max_title_length: int = 20, num_titles: int = 3) -> list:
        """
        Generate title(s) for the given text using T5.

        Args:
            text:             The article text
            max_title_length: Maximum number of words in the generated title
            num_titles:       Number of different title variations to generate

        Returns:
            List of generated title strings
        """
        if not self.is_loaded:
            self.load_model()

        import torch

        # T5 expects input in the format: "summarize: <text>"
        prompt = f"summarize: {text[:512]}"  # Limit input to 512 tokens

        inputs = self.tokenizer.encode(prompt, return_tensors="pt", max_length=512, truncation=True)

        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_length=max_title_length,
                num_beams=num_titles,          # Beam search explores multiple paths
                num_return_sequences=num_titles,
                early_stopping=True,
                no_repeat_ngram_size=2,        # Avoid repeating word pairs
            )

        titles = []
        for output in outputs:
            title = self.tokenizer.decode(output, skip_special_tokens=True)
            title = title.strip().capitalize()
            if title:
                titles.append(title)

        return titles


if __name__ == "__main__":
    # Quick demo of BasicTitleGenerator
    texts = [
        "scientists discovered new deep sea fish pacific ocean extreme pressure",
        "government policy reduce carbon emissions electric vehicles tax subsidies",
        "apple iphone new ai chip improved camera battery life foldable screen",
    ]
    titles = [
        "New Deep-Sea Fish Species Discovered in Pacific Ocean",
        "Government Launches Policy to Cut Carbon Emissions by 2030",
        "Apple Reveals New iPhone with AI Chip and Foldable Screen",
    ]

    model = BasicTitleGenerator()
    model.train(texts, titles)

    test_text = "nasa plans send astronauts moon 2026 artemis program first woman"
    results = model.generate(test_text, top_k=2)

    print("\nGenerated title suggestions:")
    for title, score in results:
        print(f"  [{score:.4f}] {title}")

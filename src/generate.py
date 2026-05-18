"""
generate.py — Generate titles for new article text.

Usage:
    python src/generate.py --text "Your article text here"
    python src/generate.py --text "Your article text here" --mode advanced
    python src/generate.py --file path/to/article.txt

Rivira Tech | https://riviratech.com/
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import clean_text
from src.model import BasicTitleGenerator, AdvancedTitleGenerator


def generate_title_basic(text: str, model_path: str = "title_model.pkl", top_k: int = 3) -> list:
    """
    Generate titles using the BasicTitleGenerator (TF-IDF).

    Loads the saved model from disk and runs inference.

    Returns list of (title, confidence_score) tuples.
    """
    model = BasicTitleGenerator()

    if not os.path.exists(model_path):
        print(f"Model file '{model_path}' not found.")
        print("Train the model first with: python src/train.py")
        sys.exit(1)

    model.load(model_path)
    clean = clean_text(text)
    return model.generate(clean, top_k=top_k)


def generate_title_advanced(text: str, num_titles: int = 3) -> list:
    """
    Generate titles using the AdvancedTitleGenerator (T5 transformer).

    Downloads model on first use (~240MB). Requires internet connection.

    Returns list of generated title strings.
    """
    gen = AdvancedTitleGenerator(model_name="t5-small")
    titles = gen.generate(text, num_titles=num_titles)
    return [(t, None) for t in titles]


def print_results(results: list, mode: str):
    """Pretty-print the generated title suggestions."""
    print("\n" + "=" * 55)
    print("  GENERATED TITLE SUGGESTIONS")
    print("=" * 55)
    for i, (title, score) in enumerate(results, 1):
        if score is not None:
            print(f"  {i}. {title}")
            print(f"     Confidence: {score:.4f}")
        else:
            print(f"  {i}. {title}")
    print("=" * 55)
    print(f"  Mode: {mode}")
    print(f"  Rivira Tech | https://riviratech.com/")
    print("=" * 55 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a title for an article using ML",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--text",
        type=str,
        help="Article text to generate a title for (in quotes)",
    )
    input_group.add_argument(
        "--file",
        type=str,
        help="Path to a .txt file containing the article text",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["basic", "advanced"],
        default="basic",
        help="Model mode:\n  basic    = TF-IDF (fast, no GPU needed)\n  advanced = T5 transformer (smarter, needs more memory)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="title_model.pkl",
        help="Path to the saved model file (basic mode only)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of title suggestions to return",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Get input text
    if args.text:
        article_text = args.text
    else:
        if not os.path.exists(args.file):
            print(f"File not found: {args.file}")
            sys.exit(1)
        with open(args.file, "r", encoding="utf-8") as f:
            article_text = f.read()

    print(f"\nInput text ({len(article_text)} characters):")
    print(f"  {article_text[:150]}{'...' if len(article_text) > 150 else ''}")

    # Generate titles
    if args.mode == "basic":
        results = generate_title_basic(article_text, model_path=args.model, top_k=args.top_k)
        print_results(results, mode="Basic (TF-IDF + Cosine Similarity)")
    else:
        print("\nLoading T5 transformer model (this may take a moment on first run)...")
        results = generate_title_advanced(article_text, num_titles=args.top_k)
        print_results(results, mode="Advanced (T5 Transformer)")


if __name__ == "__main__":
    main()

"""
train.py — Train the title generator model on the sample dataset.

Usage:
    python src/train.py
    python src/train.py --data data/sample_articles.csv
    python src/train.py --data data/sample_articles.csv --output my_model.pkl

Rivira Tech | https://riviratech.com/
"""

import os
import sys
import argparse

# Allow importing from src/ when running from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import load_dataset
from src.model import BasicTitleGenerator
from src.evaluate import evaluate_model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the Title Generator model",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/sample_articles.csv",
        help="Path to the training CSV file (must have 'text' and 'title' columns)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="title_model.pkl",
        help="Where to save the trained model file",
    )
    parser.add_argument(
        "--test-split",
        type=float,
        default=0.2,
        help="Fraction of data to use for testing (0.0 to 1.0). Default: 0.2 (20%%)",
    )
    return parser.parse_args()


def main():
    print("=" * 60)
    print("  Rivira Tech — Title Generator")
    print("  https://riviratech.com/")
    print("=" * 60)

    args = parse_args()

    # ----------------------------------------------------------------
    # STEP 1: Load and clean the dataset
    # ----------------------------------------------------------------
    print("\n[Step 1/4] Loading dataset...")
    if not os.path.exists(args.data):
        print(f"ERROR: Dataset file not found: {args.data}")
        print("Make sure you are running this from the project root directory.")
        sys.exit(1)

    df = load_dataset(args.data)
    print(f"  Total articles loaded: {len(df)}")

    # ----------------------------------------------------------------
    # STEP 2: Split into train and test sets
    # ----------------------------------------------------------------
    print(f"\n[Step 2/4] Splitting data (train/test = {1-args.test_split:.0%}/{args.test_split:.0%})...")
    from sklearn.model_selection import train_test_split

    train_df, test_df = train_test_split(df, test_size=args.test_split, random_state=42)

    train_texts = train_df["clean_text"].tolist()
    train_titles = train_df["title"].tolist()
    test_texts = test_df["clean_text"].tolist()
    test_titles = test_df["title"].tolist()

    print(f"  Training samples : {len(train_texts)}")
    print(f"  Testing samples  : {len(test_texts)}")

    # ----------------------------------------------------------------
    # STEP 3: Train the model
    # ----------------------------------------------------------------
    print("\n[Step 3/4] Training the model...")
    model = BasicTitleGenerator()
    model.train(train_texts, train_titles)

    # ----------------------------------------------------------------
    # STEP 4: Evaluate the model on test data
    # ----------------------------------------------------------------
    print("\n[Step 4/4] Evaluating the model...")
    evaluate_model(model, test_texts, test_titles)

    # ----------------------------------------------------------------
    # SAVE the trained model
    # ----------------------------------------------------------------
    model.save(args.output)
    print(f"\nModel successfully saved to: {args.output}")

    print("\n" + "=" * 60)
    print("  Training complete!")
    print("  Next step: python src/generate.py --text \"Your article text here\"")
    print("  Or run the web app: streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()

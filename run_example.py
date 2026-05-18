"""
run_example.py — Quick demo of the Title Generator.

This script:
1. Loads the training dataset
2. Trains the model
3. Generates titles for 5 example articles
4. Prints the results

Run this first to see the project working:
    python run_example.py

Rivira Tech | https://riviratech.com/
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocess import load_dataset, clean_text
from src.model import BasicTitleGenerator


BANNER = """
╔══════════════════════════════════════════════════════════════╗
║           Rivira Tech — Title Generator Demo                ║
║                  https://riviratech.com/                    ║
╚══════════════════════════════════════════════════════════════╝
"""

# ── 5 example articles to test ──────────────────────────────────────────────
EXAMPLE_ARTICLES = [
    {
        "id": 1,
        "topic": "Space Exploration",
        "text": (
            "NASA's Perseverance rover has confirmed the presence of liquid water "
            "beneath the Martian surface after detecting unusual seismic patterns. "
            "Scientists believe this discovery significantly increases the chances "
            "of finding microbial life on Mars. The findings were published in the "
            "journal Science and have been called the most important planetary "
            "science discovery of the decade."
        ),
        "expected": "NASA Confirms Liquid Water Under Mars Surface Raising Life Possibility",
    },
    {
        "id": 2,
        "topic": "Technology",
        "text": (
            "A team of engineers at Google DeepMind has developed an AI model that "
            "can generate fully functional software applications from plain English "
            "descriptions. The model called AlphaCode 3 was tested on competitive "
            "programming problems and ranked in the top 5% of human programmers. "
            "The technology could dramatically change how software is developed."
        ),
        "expected": "Google DeepMind AI Writes Code Ranking in Top 5 Percent of Programmers",
    },
    {
        "id": 3,
        "topic": "Health",
        "text": (
            "A clinical trial conducted across 15 countries found that a new drug "
            "reduces the risk of heart attacks by 60% in high-risk patients. The "
            "drug works by targeting a protein that causes plaque buildup in arteries. "
            "If approved by the FDA, it could become the most effective heart "
            "medication ever developed."
        ),
        "expected": "New Drug Cuts Heart Attack Risk by 60 Percent in Global Clinical Trial",
    },
    {
        "id": 4,
        "topic": "Environment",
        "text": (
            "The Amazon rainforest has shown signs of recovery for the first time in "
            "20 years following stricter environmental protections and reduced "
            "deforestation rates. Satellite data shows a 15% increase in forest "
            "cover in key regions of Brazil. Environmental scientists called the "
            "data encouraging but warned that continued protection is essential."
        ),
        "expected": "Amazon Rainforest Shows First Signs of Recovery in Two Decades",
    },
    {
        "id": 5,
        "topic": "Education",
        "text": (
            "India launched the world's largest free online university platform "
            "offering over 10,000 courses in 22 languages. The platform powered by "
            "artificial intelligence personalises the learning experience for each "
            "student based on their skill level and goals. Over 5 million students "
            "enrolled within the first week of launch."
        ),
        "expected": "India Launches World Largest Free AI-Powered Online University Platform",
    },
]


def main():
    print(BANNER)

    # ── Train the model ──────────────────────────────────────────────────────
    print("Step 1: Loading training data...")
    dataset_path = "data/sample_articles.csv"

    if not os.path.exists(dataset_path):
        print(f"ERROR: Dataset not found at {dataset_path}")
        print("Make sure you are running this from the project root directory.")
        sys.exit(1)

    df = load_dataset(dataset_path)

    print("\nStep 2: Training the model...")
    model = BasicTitleGenerator()
    model.train(df["clean_text"].tolist(), df["title"].tolist())

    # ── Generate titles for examples ─────────────────────────────────────────
    print("\nStep 3: Generating titles for 5 example articles...")
    print("=" * 65)

    for article in EXAMPLE_ARTICLES:
        print(f"\n[Example {article['id']}] Topic: {article['topic']}")
        print(f"  Article: {article['text'][:100]}...")
        print()

        clean = clean_text(article["text"])
        results = model.generate(clean, top_k=3)

        print(f"  Expected Title  : {article['expected']}")
        print(f"  Generated Titles:")
        for rank, (title, score) in enumerate(results, 1):
            marker = "<<< BEST" if rank == 1 else ""
            print(f"    {rank}. [{score:.3f}] {title}  {marker}")
        print("-" * 65)

    # ── Final message ────────────────────────────────────────────────────────
    print("\nDemo complete!")
    print("\nNext steps:")
    print("  1. Train on your own data:  python src/train.py --data your_data.csv")
    print("  2. Generate a custom title: python src/generate.py --text \"Your text\"")
    print("  3. Launch the web app:      streamlit run app.py")
    print("\nLearn more at https://riviratech.com/")
    print("Call us at +91 7207301237 for help!\n")


if __name__ == "__main__":
    main()

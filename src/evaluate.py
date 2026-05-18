"""
evaluate.py — Evaluate model accuracy using ROUGE score.

ROUGE (Recall-Oriented Understudy for Gisting Evaluation) measures
how much overlap there is between the generated title and the real title.

ROUGE-1: Overlap of single words
ROUGE-2: Overlap of two-word phrases
ROUGE-L: Longest matching sequence

Score range: 0.0 (no match) to 1.0 (perfect match)
A score of 0.5+ is generally considered good.

Rivira Tech | https://riviratech.com/
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def evaluate_model(model, test_texts: list, test_titles: list) -> dict:
    """
    Evaluate the model on test data and print ROUGE scores.

    Args:
        model:       A trained BasicTitleGenerator instance
        test_texts:  List of article texts (cleaned)
        test_titles: List of real titles for those articles

    Returns:
        Dictionary with average ROUGE-1, ROUGE-2, ROUGE-L scores
    """
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        use_rouge = True
    except ImportError:
        print("  Note: rouge_score not installed. Skipping ROUGE evaluation.")
        print("  Install it with: pip install rouge-score")
        use_rouge = False

    correct_top1 = 0
    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []

    print(f"\n  Evaluating on {len(test_texts)} test samples...")
    print("-" * 50)

    for i, (text, real_title) in enumerate(zip(test_texts, test_titles)):
        predictions = model.generate(text, top_k=3)
        best_title = predictions[0][0] if predictions else ""

        # Count exact top-1 match
        if best_title.lower().strip() == real_title.lower().strip():
            correct_top1 += 1

        if use_rouge and best_title:
            scores = scorer.score(real_title, best_title)
            rouge1_scores.append(scores["rouge1"].fmeasure)
            rouge2_scores.append(scores["rouge2"].fmeasure)
            rougeL_scores.append(scores["rougeL"].fmeasure)

        # Print a few examples
        if i < 3:
            print(f"  Sample {i+1}:")
            print(f"    Real title:      {real_title}")
            print(f"    Generated title: {best_title}")
            print()

    if test_texts:
        top1_accuracy = correct_top1 / len(test_texts)
        print(f"  Exact Match Accuracy (Top-1): {top1_accuracy:.1%}")

    results = {}
    if use_rouge and rouge1_scores:
        avg_r1 = sum(rouge1_scores) / len(rouge1_scores)
        avg_r2 = sum(rouge2_scores) / len(rouge2_scores)
        avg_rL = sum(rougeL_scores) / len(rougeL_scores)

        print(f"  ROUGE-1 Score: {avg_r1:.4f}  (word overlap)")
        print(f"  ROUGE-2 Score: {avg_r2:.4f}  (phrase overlap)")
        print(f"  ROUGE-L Score: {avg_rL:.4f}  (sequence overlap)")

        results = {"rouge1": avg_r1, "rouge2": avg_r2, "rougeL": avg_rL}

    print("-" * 50)
    return results

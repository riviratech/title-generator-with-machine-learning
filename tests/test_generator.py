"""
test_generator.py — Tests for the Title Generator.

Run tests with:
    python -m pytest tests/
    python -m pytest tests/ -v    (verbose output)

Rivira Tech | https://riviratech.com/
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import clean_text, get_top_keywords
from src.model import BasicTitleGenerator


# ── Tests for preprocess.py ──────────────────────────────────────────────────

class TestPreprocess:
    def test_clean_text_lowercase(self):
        result = clean_text("Hello WORLD")
        assert result == result.lower(), "Text should be lowercased"

    def test_clean_text_removes_punctuation(self):
        result = clean_text("Hello, World!!!")
        assert "!" not in result
        assert "," not in result

    def test_clean_text_removes_numbers(self):
        result = clean_text("There are 42 scientists in 2025")
        assert "42" not in result
        assert "2025" not in result

    def test_clean_text_removes_stop_words(self):
        result = clean_text("The cat is on the mat")
        # "the", "is", "on" are stop words and should be removed
        words = result.split()
        assert "the" not in words
        assert "is" not in words

    def test_clean_text_empty_string(self):
        result = clean_text("")
        assert result == ""

    def test_clean_text_non_string(self):
        result = clean_text(None)
        assert result == ""

    def test_clean_text_normal_sentence(self):
        result = clean_text("Scientists discovered a new species of deep sea fish")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_get_top_keywords_returns_list(self):
        result = get_top_keywords("scientists discovered deep sea fish pacific ocean")
        assert isinstance(result, list)

    def test_get_top_keywords_respects_n(self):
        result = get_top_keywords("scientists discovered deep sea fish pacific ocean trench extreme pressure darkness", n=3)
        assert len(result) <= 3

    def test_get_top_keywords_empty_text(self):
        result = get_top_keywords("")
        assert result == []


# ── Tests for model.py ───────────────────────────────────────────────────────

class TestBasicTitleGenerator:
    @pytest.fixture
    def trained_model(self):
        """Create and return a trained model for reuse in tests."""
        texts = [
            "scientists discovered deep sea fish pacific ocean trench extreme pressure darkness bioluminescent",
            "government policy reduce carbon emissions electric vehicles tax subsidies charging infrastructure",
            "apple iphone new ai chip improved camera battery life foldable screen",
            "researchers mit machine learning model detect alzheimers disease mri scans accuracy",
            "startup hyderabad hackathon app farmers predict crop diseases smartphone cameras",
        ]
        titles = [
            "New Deep-Sea Fish Species Discovered in Pacific Ocean",
            "Government Launches Policy to Cut Carbon Emissions by 2030",
            "Apple Reveals New iPhone with AI Chip and Foldable Screen",
            "MIT AI Model Detects Alzheimer's Early with 94% Accuracy",
            "Hyderabad Startup Wins Hackathon with AI Crop Disease App",
        ]
        model = BasicTitleGenerator()
        model.train(texts, titles)
        return model

    def test_model_trains_without_error(self, trained_model):
        assert trained_model.is_trained is True

    def test_generate_returns_list(self, trained_model):
        results = trained_model.generate("scientists ocean fish", top_k=3)
        assert isinstance(results, list)

    def test_generate_returns_correct_count(self, trained_model):
        results = trained_model.generate("scientists ocean fish", top_k=2)
        assert len(results) == 2

    def test_generate_returns_tuples(self, trained_model):
        results = trained_model.generate("scientists ocean fish", top_k=1)
        assert len(results) == 1
        title, score = results[0]
        assert isinstance(title, str)
        assert isinstance(score, float)

    def test_generate_score_in_range(self, trained_model):
        results = trained_model.generate("scientists discovered fish ocean", top_k=3)
        for _, score in results:
            assert 0.0 <= score <= 1.0, f"Score {score} is outside [0, 1]"

    def test_generate_best_result_first(self, trained_model):
        results = trained_model.generate("scientists discovered fish ocean", top_k=3)
        scores = [score for _, score in results]
        assert scores == sorted(scores, reverse=True), "Results should be sorted best first"

    def test_generate_raises_if_not_trained(self):
        model = BasicTitleGenerator()
        with pytest.raises(RuntimeError):
            model.generate("any text")

    def test_save_and_load(self, trained_model, tmp_path):
        save_path = str(tmp_path / "test_model.pkl")
        trained_model.save(save_path)

        new_model = BasicTitleGenerator()
        new_model.load(save_path)
        assert new_model.is_trained is True

        results = new_model.generate("scientists ocean fish", top_k=1)
        assert len(results) == 1

    def test_load_nonexistent_file(self):
        model = BasicTitleGenerator()
        with pytest.raises(FileNotFoundError):
            model.load("nonexistent_model.pkl")


# ── Integration test ─────────────────────────────────────────────────────────

class TestIntegration:
    def test_full_pipeline(self):
        """Test the full pipeline: clean text → train → generate."""
        raw_texts = [
            "Scientists at MIT discovered a breakthrough in quantum computing.",
            "The stock market hit record highs following strong earnings.",
        ]
        titles = [
            "MIT Scientists Achieve Quantum Computing Breakthrough",
            "Stock Market Hits Record High on Strong Earnings",
        ]

        clean_texts = [clean_text(t) for t in raw_texts]

        model = BasicTitleGenerator()
        model.train(clean_texts, titles)

        test_input = clean_text("Researchers achieved a new milestone in quantum physics today.")
        results = model.generate(test_input, top_k=2)

        assert len(results) > 0
        best_title, best_score = results[0]
        assert isinstance(best_title, str)
        assert 0.0 <= best_score <= 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

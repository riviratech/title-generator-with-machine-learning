"""
app.py — Interactive web app for the Title Generator.

Launch with:
    streamlit run app.py

Then open: http://localhost:8501

Rivira Tech | https://riviratech.com/
"""

import os
import sys
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocess import load_dataset, clean_text
from src.model import BasicTitleGenerator

# ── Page configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Title Generator | Rivira Tech",
    page_icon="📰",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .main-header {
        text-align: center;
        color: #1a73e8;
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        text-align: center;
        color: #5f6368;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .result-card {
        background: #f0f7ff;
        border-left: 4px solid #1a73e8;
        padding: 1rem 1.5rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0;
    }
    .result-title {
        font-size: 1.2rem;
        font-weight: 600;
        color: #202124;
    }
    .score-badge {
        background: #e8f0fe;
        color: #1a73e8;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .footer {
        text-align: center;
        color: #9aa0a6;
        font-size: 0.85rem;
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #e8eaed;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Load and cache the model ──────────────────────────────────────────────────
@st.cache_resource
def load_model():
    """Load model once and cache it for fast subsequent requests."""
    model = BasicTitleGenerator()
    model_path = "title_model.pkl"

    if os.path.exists(model_path):
        model.load(model_path)
    else:
        # Train on-the-fly if no saved model exists
        df = load_dataset("data/sample_articles.csv")
        model.train(df["clean_text"].tolist(), df["title"].tolist())
        model.save(model_path)

    return model


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### About")
    st.markdown(
        "This tool uses **Machine Learning** to automatically "
        "generate article titles from your text.\n\n"
        "Built by [Rivira Tech](https://riviratech.com/)"
    )
    st.divider()

    st.markdown("### Settings")
    top_k = st.slider("Number of title suggestions", min_value=1, max_value=5, value=3)

    st.divider()
    st.markdown("### How It Works")
    st.markdown(
        "1. Your text is cleaned and converted to numbers (TF-IDF)\n"
        "2. The model compares it to learned article patterns\n"
        "3. The most relevant titles are returned"
    )
    st.divider()

    st.markdown("### Contact Us")
    st.markdown(
        "- [Website](https://riviratech.com/)\n"
        "- [Facebook](https://www.facebook.com/profile.php?id=61567592455737)\n"
        "- [Instagram](https://www.instagram.com/rivira_technology/)\n"
        "- Phone: +91 7207301237"
    )


# ── Main content ──────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">AI Title Generator</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Paste your article below and get AI-generated title suggestions instantly</div>',
    unsafe_allow_html=True,
)

# Load model
with st.spinner("Loading model..."):
    model = load_model()

# Text input area
article_text = st.text_area(
    "Paste your article or paragraph here",
    placeholder=(
        "Example: Scientists have discovered a new species of deep-sea fish "
        "near the Pacific Ocean trench that can survive extreme pressure and "
        "complete darkness. The fish was found at a depth of 8,000 meters..."
    ),
    height=200,
)

# Try sample articles
st.markdown("**Or try one of these samples:**")
sample_col1, sample_col2, sample_col3 = st.columns(3)

samples = {
    "Science": (
        "Scientists have discovered a new species of deep-sea fish near the Pacific Ocean "
        "trench that can survive extreme pressure and complete darkness. The fish was found "
        "at 8,000 meters depth and has bioluminescent features never seen before."
    ),
    "Technology": (
        "Google DeepMind launched a new AI model that can write and debug software code "
        "from plain English instructions. The model ranked in the top 5% of human "
        "programmers in competitive coding challenges."
    ),
    "Health": (
        "A clinical trial found that a new drug reduces the risk of heart attacks by 60% "
        "in high-risk patients. The drug targets plaque buildup in arteries and could "
        "become the most effective heart medication ever developed."
    ),
}

if sample_col1.button("Science Sample"):
    article_text = samples["Science"]
    st.rerun()

if sample_col2.button("Technology Sample"):
    article_text = samples["Technology"]
    st.rerun()

if sample_col3.button("Health Sample"):
    article_text = samples["Health"]
    st.rerun()

# Generate button
generate_clicked = st.button("Generate Title", type="primary", use_container_width=True)

# Show results
if generate_clicked and article_text.strip():
    with st.spinner("Generating title suggestions..."):
        cleaned = clean_text(article_text)
        if len(cleaned.split()) < 3:
            st.warning("Please enter a longer article (at least a few sentences).")
        else:
            results = model.generate(cleaned, top_k=top_k)

    st.markdown("### Generated Title Suggestions")
    for i, (title, score) in enumerate(results, 1):
        pct = round(score * 100, 1)
        st.markdown(
            f'<div class="result-card">'
            f'<div class="result-title">{i}. {title}</div>'
            f'<br/><span class="score-badge">Confidence: {pct}%</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

    st.success(f"Generated {len(results)} title suggestion(s)!")

elif generate_clicked:
    st.warning("Please paste some article text before clicking Generate.")

# Footer
st.markdown(
    """
    <div class="footer">
        Made with ❤️ by
        <a href="https://riviratech.com/" target="_blank">Rivira Tech</a>
        — Become an AI Engineer. Build Real-World AI Products.<br/>
        📱 +91 7207301237
    </div>
    """,
    unsafe_allow_html=True,
)

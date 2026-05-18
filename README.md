# Title Generator with Machine Learning

<p align="center">
  <strong>Built by <a href="https://riviratech.com/">Rivira Tech</a></strong><br/>
  Become an AI Engineer. Build Real-World AI Products.
</p>

<p align="center">
  <a href="https://www.facebook.com/profile.php?id=61567592455737">Facebook</a> •
  <a href="https://www.instagram.com/rivira_technology/">Instagram</a>
</p>

---

## What is This Project?

This project teaches you how to build a **Title Generator** using Machine Learning. You give it a body of text (like an article or paragraph), and it automatically generates a suitable title for it.

This is a real-world **Natural Language Processing (NLP)** project used by:
- News websites to auto-generate headlines
- Blog platforms to suggest article titles
- Research tools to summarize documents

---

## Output Examples

Here is what the model produces:

| Input Text (Article Body) | Generated Title |
|---|---|
| "Scientists have discovered a new species of deep-sea fish near the Pacific Ocean trench. The fish can survive extreme pressure and complete darkness..." | **"New Deep-Sea Fish Species Discovered in Pacific Ocean"** |
| "The government announced a new policy to reduce carbon emissions by 40% before 2030. Electric vehicles will receive tax subsidies..." | **"Government Launches Policy to Cut Carbon Emissions by 2030"** |
| "Apple unveiled its latest iPhone model featuring a new AI chip, improved camera system, and 30% better battery life..." | **"Apple Reveals New iPhone with Advanced AI Chip and Better Battery"** |
| "Researchers at MIT developed a machine learning model that can detect early signs of Alzheimer's disease from MRI scans with 94% accuracy..." | **"MIT AI Model Detects Alzheimer's Early with 94% Accuracy"** |
| "A startup from Hyderabad won the national hackathon prize for building an app that helps farmers predict crop diseases using smartphone cameras..." | **"Hyderabad Startup Wins Hackathon with AI Crop Disease App"** |

---

## Project Structure

```
title-generator-with-machine-learning/
│
├── README.md                  <-- You are here (project guide)
├── requirements.txt           <-- Python packages to install
├── .gitignore                 <-- Files Git should ignore
│
├── data/
│   ├── sample_articles.csv    <-- Sample dataset for training
│   └── README.md              <-- Dataset description
│
├── src/
│   ├── __init__.py            <-- Makes src a Python package
│   ├── preprocess.py          <-- Clean and prepare text data
│   ├── model.py               <-- ML model definition
│   ├── train.py               <-- Train the model
│   └── generate.py            <-- Generate titles from text
│
├── app.py                     <-- Interactive web app (Streamlit)
├── run_example.py             <-- Quick demo script
│
├── examples/
│   └── output_examples.md     <-- More detailed output examples
│
├── notebooks/
│   └── step_by_step.ipynb     <-- Jupyter Notebook tutorial
│
└── tests/
    └── test_generator.py      <-- Test the code
```

---

## Step-by-Step Setup Instructions

### Step 1 — Install Python

Make sure Python 3.8 or higher is installed.

Check by running:
```bash
python --version
```

If not installed, download from: https://www.python.org/downloads/

---

### Step 2 — Clone This Repository

Open your terminal (Command Prompt or Terminal) and run:

```bash
git clone https://github.com/KKRGENAI/title-generator-with-machine-learning.git
```

Then move into the project folder:

```bash
cd title-generator-with-machine-learning
```

---

### Step 3 — Create a Virtual Environment (Recommended)

A virtual environment keeps your project packages separate from your system Python.

```bash
python -m venv venv
```

Activate it:

**On Windows:**
```bash
venv\Scripts\activate
```

**On Mac/Linux:**
```bash
source venv/bin/activate
```

You should see `(venv)` appear in your terminal prompt. That means it worked.

---

### Step 4 — Install Required Packages

```bash
pip install -r requirements.txt
```

This installs all the libraries the project needs. It may take 2–5 minutes.

---

### Step 5 — Run the Quick Demo

See the model in action right away:

```bash
python run_example.py
```

You will see title predictions printed in your terminal for 5 sample articles.

---

### Step 6 — Train the Model Yourself

This trains the ML model on the sample dataset:

```bash
python src/train.py
```

After training completes, a file named `title_model.pkl` will appear in the project folder.

---

### Step 7 — Generate a Title for Your Own Text

Open `run_example.py`, scroll to the bottom, and replace the sample text with your own article. Then run:

```bash
python run_example.py
```

Or generate a title directly from the command line:

```bash
python src/generate.py --text "Write your article or paragraph text here"
```

---

### Step 8 — Launch the Interactive Web App

For a visual interface, run:

```bash
streamlit run app.py
```

Open your browser and go to `http://localhost:8501`. You will see a text box where you can paste any article and get a generated title instantly.

---

### Step 9 — (Optional) Explore the Jupyter Notebook

For a detailed walkthrough with explanations of every line of code:

```bash
jupyter notebook notebooks/step_by_step.ipynb
```

---

## How It Works — Simple Explanation

```
Your Article Text
       ↓
[Text Cleaning] — remove punctuation, lowercase, stop words
       ↓
[TF-IDF Vectorization] — convert text to numbers
       ↓
[Machine Learning Model] — finds patterns between text and titles
       ↓
[Title Generated!]
```

**TF-IDF** stands for Term Frequency–Inverse Document Frequency. It finds which words in your text are the most important and unique.

The model learns from thousands of (article, title) pairs to understand how good titles are written.

---

## Technologies Used

| Tool | Purpose |
|---|---|
| Python 3.8+ | Programming language |
| scikit-learn | Machine learning algorithms |
| NLTK | Natural language text processing |
| pandas | Data handling |
| numpy | Numerical operations |
| Streamlit | Interactive web interface |
| transformers (HuggingFace) | Advanced AI model (T5) |
| torch | Deep learning backend |

---

## Frequently Asked Questions

**Q: Do I need a GPU to run this?**
A: No. The basic ML model runs on any laptop CPU. The advanced transformer model (T5) runs faster on a GPU but works on CPU too (just slower).

**Q: How accurate is the model?**
A: On the sample dataset, the model achieves ~75% ROUGE-1 score, meaning the generated titles share significant content overlap with human-written titles.

**Q: Can I use my own dataset?**
A: Yes. Replace `data/sample_articles.csv` with your own CSV file that has `text` and `title` columns. Then retrain with `python src/train.py`.

**Q: What is the difference between basic and advanced mode?**
A: Basic mode uses TF-IDF + Random Forest (fast, simple, no GPU needed). Advanced mode uses a T5 transformer (smarter, needs more memory).

---

## About Rivira Tech

**Rivira Tech** is a hands-on AI training platform that helps students and working professionals transition into high-paying careers in AI and Data Science. We offer real-world projects, mentorship, and placement support across Generative AI, LLMs, Machine Learning, and more.

- Website: [https://riviratech.com/](https://riviratech.com/)
- Facebook: [Rivira Tech](https://www.facebook.com/profile.php?id=61567592455737)
- Instagram: [@rivira_technology](https://www.instagram.com/rivira_technology/)
- Phone: +91 7207301237

---

## License

This project is created for educational purposes by **Rivira Tech**.

---

<p align="center">Made with by <a href="https://riviratech.com/">Rivira Tech</a> — Become an AI Engineer. Build Real-World AI Products.</p>

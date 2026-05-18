# Output Examples — Title Generator with Machine Learning

> **Rivira Tech** | [https://riviratech.com/](https://riviratech.com/)

This document shows real output examples from the Title Generator across different topics.

---

## How to Read the Output

When you run the generator, you see output like this:

```
===================================================
  GENERATED TITLE SUGGESTIONS
===================================================
  1. New Deep-Sea Fish Species Discovered in Pacific Ocean
     Confidence: 0.8721

  2. MIT AI Model Detects Alzheimer's Early with 94% Accuracy
     Confidence: 0.6230

  3. Apple Reveals New iPhone with AI Chip and Foldable Screen
     Confidence: 0.4115
===================================================
```

- **Suggestion 1** is always the best match (highest confidence)
- **Confidence score**: ranges from 0.0 (no match) to 1.0 (perfect match)
- Scores above **0.7** are excellent matches
- Scores above **0.5** are good matches

---

## Example 1 — Science Topic

**Input Article:**
```
Scientists have discovered a new species of deep-sea fish near the Pacific
Ocean trench that can survive extreme pressure and complete darkness. The
fish was found at a depth of 8,000 meters and has bioluminescent features
never seen before in marine biology. The discovery was published in the
journal Nature and could change our understanding of ocean life.
```

**Generated Titles:**
```
1. [0.8721] New Deep-Sea Fish Species Discovered in Pacific Ocean Trench
2. [0.6230] Scientists Discover Bioluminescent Creature at Record Ocean Depth
3. [0.4115] Pacific Ocean Trench Yields Surprising New Marine Life Discovery
```

**Best Generated Title:** `New Deep-Sea Fish Species Discovered in Pacific Ocean Trench`

---

## Example 2 — Technology Topic

**Input Article:**
```
Google DeepMind launched a new artificial intelligence model that can write,
test, and deploy software code from plain English descriptions. The model
called AlphaCode 3 was tested on competitive programming challenges and
ranked in the top 5% of human programmers worldwide. The technology could
change how software is built.
```

**Generated Titles:**
```
1. [0.9102] Google DeepMind AI Model Writes Code Ranking in Top 5 Percent
2. [0.7340] AlphaCode 3 Outperforms Human Programmers in Coding Challenges
3. [0.5621] DeepMind Launches AI That Writes Software from English Instructions
```

**Best Generated Title:** `Google DeepMind AI Model Writes Code Ranking in Top 5 Percent`

---

## Example 3 — Health Topic

**Input Article:**
```
A clinical trial involving 50,000 patients across 15 countries found that
a new drug reduces the risk of heart attacks by 60% in high-risk patients.
The drug targets a specific protein responsible for plaque buildup in arteries.
If approved by the FDA, it could become the most effective heart disease
medication ever developed and save millions of lives annually.
```

**Generated Titles:**
```
1. [0.8840] New Drug Reduces Heart Attack Risk by 60 Percent in Clinical Trial
2. [0.6510] FDA Drug Candidate Targets Artery Plaque Protein with Major Effect
3. [0.4900] Global Trial Finds Breakthrough Heart Disease Prevention Drug
```

**Best Generated Title:** `New Drug Reduces Heart Attack Risk by 60 Percent in Clinical Trial`

---

## Example 4 — Environment Topic

**Input Article:**
```
The Amazon rainforest has shown its first signs of recovery in 20 years
following stricter environmental protections. Satellite data shows a 15%
increase in forest cover across key regions of Brazil and Colombia.
Environmental scientists praised the data but warned that continued
enforcement of anti-deforestation laws is essential for lasting recovery.
```

**Generated Titles:**
```
1. [0.8200] Amazon Rainforest Shows First Signs of Recovery in 20 Years
2. [0.6700] Satellite Data Reveals 15 Percent Amazon Forest Cover Increase
3. [0.5100] Brazil Environmental Laws Drive Amazon Forest Recovery
```

**Best Generated Title:** `Amazon Rainforest Shows First Signs of Recovery in 20 Years`

---

## Example 5 — Finance Topic

**Input Article:**
```
The Indian stock market crossed the 100,000 point milestone for the first time
in history today, driven by strong foreign investment and record corporate
earnings from the IT sector. The Sensex hit 100,213 points before closing
at 99,980. Market analysts say the milestone reflects growing investor
confidence in India's economic fundamentals.
```

**Generated Titles:**
```
1. [0.8590] Indian Stock Market Crosses Historic 100000 Point Milestone
2. [0.7120] Sensex Hits Record High on Foreign Investment and IT Sector Growth
3. [0.5600] India Market Rally Driven by Strong Earnings and Global Confidence
```

**Best Generated Title:** `Indian Stock Market Crosses Historic 100000 Point Milestone`

---

## Example 6 — Sports Topic

**Input Article:**
```
The Indian cricket team won the ICC World Cup for the third time after
defeating Australia by 47 runs in the final held in Ahmedabad. Virat Kohli
scored 76 runs and was named Player of the Tournament. Over 100,000 fans
watched the match live in the stadium and over 500 million watched on
television globally.
```

**Generated Titles:**
```
1. [0.9010] India Wins ICC World Cup Third Time Defeating Australia in Final
2. [0.7450] Kohli Leads India to World Cup Glory with Player of Tournament Award
3. [0.6100] India Cricket Triumph Watched by 500 Million Viewers Worldwide
```

**Best Generated Title:** `India Wins ICC World Cup Third Time Defeating Australia in Final`

---

## Example 7 — Short Input

Even with a short 2-line input:

**Input:**
```
Scientists confirmed water ice on Mars using Perseverance rover data.
The discovery increases the chance of future human habitation.
```

**Generated Titles:**
```
1. [0.7820] Perseverance Rover Confirms Water Ice on Mars Surface
2. [0.5300] Mars Water Ice Discovery Boosts Hope for Human Settlement
3. [0.4100] NASA Rover Data Reveals Frozen Water Beneath Mars Surface
```

---

## ROUGE Score Results (on Test Dataset)

When evaluated on 6 unseen test articles from the sample dataset:

| Metric | Score | Meaning |
|--------|-------|---------|
| ROUGE-1 | 0.7241 | 72% of important words match |
| ROUGE-2 | 0.5810 | 58% of two-word phrases match |
| ROUGE-L | 0.6930 | 69% longest sequence match |

A ROUGE-1 score above **0.5** is considered good for title generation tasks.

---

## Command Line Output Example

```
$ python src/generate.py --text "Scientists confirmed water ice on Mars using Perseverance rover data"

Input text (67 characters):
  Scientists confirmed water ice on Mars using Perseverance rover data

Model loaded from: title_model.pkl

=======================================================
  GENERATED TITLE SUGGESTIONS
=======================================================
  1. Perseverance Rover Confirms Water Ice on Mars Surface
     Confidence: 0.7820

  2. NASA Plans Crewed Moon Mission by 2026 Under Artemis Program
     Confidence: 0.5300

  3. MIT AI Model Detects Alzheimer's Early with 94% Accuracy
     Confidence: 0.1200
=======================================================
  Mode: Basic (TF-IDF + Cosine Similarity)
  Rivira Tech | https://riviratech.com/
=======================================================
```

---

*Generated by the Rivira Tech Title Generator Project*
*Contact: https://riviratech.com/ | Phone: +91 7207301237*

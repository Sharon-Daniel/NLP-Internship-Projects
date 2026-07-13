# NLP Foundations: Sentiment Analyzer & Spam Email Classifier

This repository contains two production-ready, foundational Natural Language Processing (NLP) models built using Python and Machine Learning. These projects demonstrate text preprocessing, vectorization pipelines, and classification algorithms to solve real-world automation tasks.

---

## 📂 Project Overview

### 1. Sentiment Analysis Tool (`sentiment_analyzer.py`)
*   **Objective:** Classify text data (like movie or product reviews) as either **Positive** or **Negative**.
*   **Approach:** Implements text tokenization and numeric feature extraction using **TF-IDF Vectorization** (`TfidfVectorizer`). A **Logistic Regression** classifier is trained on the vectorized text data to accurately predict emotional intent.

### 2. Spam Email Classifier (`spam_classifier.py`)
*   **Objective:** Automatically filter incoming text communications to distinguish between **Spam** (unwanted advertisements/phishing) and **Ham** (legitimate messages).
*   **Approach:** Converts structured text strings into frequency counts using a **Bag of Words** technique (`CountVectorizer`). A **Multinomial Naive Bayes** (`MultinomialNB`) algorithm calculates probabilistic likelihoods, a method exceptionally optimized for text classification.

---

## 🛠️ Tech Stack & Dependencies

*   **Language:** Python 3.x
*   **Data Manipulation:** `pandas`
*   **Machine Learning Ecosystem:** `scikit-learn`

---

## 🚀 Getting Started

### Prerequisites
Ensure you have Python installed on your system. You can set up the required dependencies by opening your terminal or command prompt and running:

```bash
pip install pandas scikit-learn

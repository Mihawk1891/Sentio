"""
Preprocessing utilities for reply classification.

Two levels of cleaning:
1. heavy_clean() - for classical ML baselines (TF-IDF, Logistic Regression)
   - aggressive normalization, lemmatization, stopword removal
2. light_clean() - for transformer models (DistilBERT, BERT)
   - minimal normalization (lowercasing, placeholders for URL/email)
"""

import re
from typing import List

# Load spaCy only when needed
nlp = None

def load_spacy():
    global nlp
    if nlp is None:
        try:
            import spacy
            nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
        except OSError:
            nlp = None
            print("⚠️ spaCy model not found. Run: python -m spacy download en_core_web_sm")
    return nlp

# ---------- LIGHT CLEANING (for transformers) ----------
def light_clean(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    text = text.strip().lower()
    text = re.sub(r"https?://\S+|www\.\S+", " <URL> ", text)
    text = re.sub(r"\S+@\S+", " <EMAIL> ", text)
    text = re.sub(r"\s+", " ", text)
    return text

# ---------- HEAVY CLEANING (for baselines) ----------
def heavy_clean(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    text = text.strip().lower()

    # Replace entities
    text = re.sub(r"https?://\S+|www\.\S+", " <URL> ", text)
    text = re.sub(r"\S+@\S+", " <EMAIL> ", text)
    text = re.sub(r"\d+", " <NUM> ", text)

    # Reduce repeated punctuation
    text = re.sub(r"([!?.]){2,}", r"\1", text)

    # Remove punctuation except basic tone markers
    text = re.sub(r"[^\w\s!?]", " ", text)

    # Collapse spaces
    text = re.sub(r"\s+", " ", text)

    # Lemmatization + stopword removal
    nlp = load_spacy()
    if nlp:
        doc = nlp(text)
        tokens = [token.lemma_ for token in doc if not token.is_stop]
        text = " ".join(tokens)
    else:
        # Fallback if spaCy is not available
        stop_words = {
            'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours',
            'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her', 'hers',
            'herself', 'it', 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves',
            'what', 'which', 'who', 'whom', 'this', 'that', 'these', 'those', 'am', 'is', 'are',
            'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does',
            'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until',
            'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into',
            'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down',
            'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here',
            'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more',
            'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so',
            'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', 'should', 'now'
        }
        words = text.split()
        words = [word for word in words if word not in stop_words]
        text = " ".join(words)

    return text

# ---------- Batch helpers ----------
def batch_light_clean(texts: List[str]) -> List[str]:
    return [light_clean(t) for t in texts]

def batch_heavy_clean(texts: List[str]) -> List[str]:
    return [heavy_clean(t) for t in texts]
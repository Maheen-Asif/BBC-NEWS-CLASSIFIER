"""
Shared text preprocessing for the BBC News Classifier.

This ONE function is used by both train_model.py (training) and app.py (prediction),
so the text is always cleaned in exactly the same way.

Steps: lowercase -> remove HTML tags -> remove URLs -> remove punctuation,
special characters and numbers -> tokenization -> stopword removal
(and 1-2 letter fragments) -> lemmatization.
"""

import re

import nltk


def ensure_nltk_resources():
    """Download the NLTK data packages only if they are missing."""
    resources = {
        "tokenizers/punkt": "punkt",
        "tokenizers/punkt_tab": "punkt_tab",
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
        "corpora/omw-1.4": "omw-1.4",
    }
    for path, name in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(name, quiet=True)
            except Exception as e:  # e.g. no internet
                print(f"Warning: could not download NLTK resource '{name}': {e}")


ensure_nltk_resources()

from nltk.corpus import stopwords          # noqa: E402
from nltk.stem import WordNetLemmatizer     # noqa: E402
from nltk.tokenize import word_tokenize     # noqa: E402

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)")
HTML_PATTERN = re.compile(r"<.*?>")
NON_LETTER_PATTERN = re.compile(r"[^a-z\s]")   # punctuation, special characters, numbers
MULTI_SPACE_PATTERN = re.compile(r"\s+")


def preprocess_text(text):
    """Clean one news article and return the cleaned string."""
    if not isinstance(text, str):
        return ""
    text = text.lower()                          # 1. lowercase
    text = HTML_PATTERN.sub(" ", text)           # 2. remove HTML tags
    text = URL_PATTERN.sub(" ", text)            # 3. remove URLs
    text = NON_LETTER_PATTERN.sub(" ", text)     # 4. remove punctuation, symbols, numbers
    text = MULTI_SPACE_PATTERN.sub(" ", text).strip()
    try:
        tokens = word_tokenize(text)             # 5. tokenization
    except LookupError:
        tokens = text.split()                    # safe fallback
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]   # 6. stopwords
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]                   # 7. lemmatization
    return " ".join(tokens)

"""Text preprocessing helpers shared by training and prediction.

The exact same cleaning function is used when the model is trained and when a
new message is classified, so the model always sees text in the same format.
"""

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

# NLTK data packages required by the preprocessing pipeline.
NLTK_RESOURCES = {
    "stopwords": "corpora/stopwords",
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
}


def ensure_nltk_data():
    """Download the small NLTK packages used here if they are missing."""
    for package, resource_path in NLTK_RESOURCES.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package, quiet=True)


ensure_nltk_data()

STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


def clean_text(text):
    """Lowercase, tokenize and clean a message, then return it as one string.

    Steps:
    1. Lowercase the text.
    2. Remove URLs and anything that is not a letter (numbers, punctuation,
       emojis, currency signs and so on).
    3. Split the text into words (tokenization).
    4. Drop stop words and single-character tokens.
    5. Reduce each word to its stem (e.g. "winning" -> "win").
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)

    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in STOP_WORDS and len(word) > 1]
    tokens = [STEMMER.stem(word) for word in tokens]

    return " ".join(tokens)

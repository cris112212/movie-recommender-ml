# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""
stem_tokenizer.py — Custom NLTK stemming tokenizer for TF-IDF vectorisation.

Lowercases text, strips non-alphabetic characters, removes English stop words,
and applies Snowball stemming so that 'running', 'runs', and 'ran' all reduce
to the same root token before indexing.
"""

import re
from nltk import word_tokenize
from nltk.stem import SnowballStemmer
from nltk.corpus import stopwords
import nltk

nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words("english"))


class StemTokenizer:
    """Callable tokenizer that lowercases, strips punctuation, and Snowball-stems tokens.

    Designed as a drop-in ``tokenizer`` argument for scikit-learn's
    ``TfidfVectorizer``.

    Example
    -------
    >>> tok = StemTokenizer()
    >>> tok("The movies are running and jumping")
    ['movi', 'run', 'jump']
    """

    ignore_tokens = {",", ".", ";", ":", '"', "``", "''", "`"}

    def __init__(self):
        self.stemmer = SnowballStemmer("english")

    def __call__(self, doc: str) -> list[str]:
        doc = doc.lower()
        tokens = word_tokenize(re.sub("[^a-z' ]", "", doc))
        return [
            self.stemmer.stem(t)
            for t in tokens
            if t not in self.ignore_tokens and t not in stop_words
        ]


tokenizer = StemTokenizer()
"""Code-aware tokenizer and BM25 scoring."""

from __future__ import annotations

import math
import re
from collections import Counter

K1 = 1.5
B = 0.75

# Runs of word characters; paths, dots and punctuation all separate them.
_WORD = re.compile(r"\w+")
# "HTTPServer2" -> "HTTP", "Server", "2"
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_MAX_WORD_CHARS = 100  # longer runs are encoded blobs, not identifiers


def tokenize(text: str) -> list[str]:
    """Lowercased identifiers plus their snake_case and camelCase parts."""
    tokens: list[str] = []
    for word in _WORD.findall(text):
        if len(word) > _MAX_WORD_CHARS or not word.strip("_"):
            continue
        full = word.lower()
        tokens.append(full)
        parts: list[str] = []
        for piece in word.split("_"):
            if piece:
                split = _CAMEL.findall(piece) if piece.isascii() else [piece]
                parts.extend(part.lower() for part in split)
        if parts != [full]:
            tokens.extend(parts)
    return tokens


class BM25:
    """BM25 with the non-negative (Lucene) IDF, over one repository's documents."""

    def __init__(self, documents: list[list[str]]) -> None:
        self._counts = [Counter(doc) for doc in documents]
        self._lengths = [len(doc) for doc in documents]
        self._average = sum(self._lengths) / len(documents) if documents else 0.0
        self._document_frequency: Counter[str] = Counter()
        for counts in self._counts:
            self._document_frequency.update(counts.keys())

    def scores(self, query: list[str]) -> list[float]:
        total = len(self._counts)
        result = [0.0] * total
        for term in dict.fromkeys(query):
            frequency = self._document_frequency.get(term)
            if not frequency:
                continue
            idf = math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for index, counts in enumerate(self._counts):
                tf = counts.get(term)
                if tf:
                    norm = K1 * (1 - B + B * self._lengths[index] / self._average)
                    result[index] += idf * tf * (K1 + 1) / (tf + norm)
        return result

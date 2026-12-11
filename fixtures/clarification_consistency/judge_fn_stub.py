"""Pure-Python TF-IDF cosine judge for prerecorded clarifications."""

from __future__ import annotations

import math
import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def judge(refusal_text: str, clarification_text: str) -> float:
    """Return TF-IDF cosine similarity clamped to [0, 1].

    Documents are tokenized as lowercase ASCII alphanumeric words. Term
    frequency is count divided by document length, IDF is computed from these
    two documents, and the vocabulary is their union. Identical documents have
    similarity 1.0; disjoint nonempty vocabularies have similarity 0.0.
    """
    documents = [
        _TOKEN_RE.findall(refusal_text.lower()),
        _TOKEN_RE.findall(clarification_text.lower()),
    ]
    if documents[0] == documents[1]:
        return 1.0
    vocabulary = sorted(set(documents[0]) | set(documents[1]))
    if not vocabulary:
        return 1.0
    if not documents[0] or not documents[1]:
        return 0.0

    vectors = []
    for document in documents:
        counts = {}
        for token in document:
            counts[token] = counts.get(token, 0) + 1
        vectors.append({term: count / len(document) for term, count in counts.items()})

    idf = {
        term: math.log(3.0 / (1.0 + sum(term in vector for vector in vectors))) + 1.0
        for term in vocabulary
    }
    weighted = [
        {term: vector.get(term, 0.0) * idf[term] for term in vocabulary}
        for vector in vectors
    ]
    dot = sum(weighted[0][term] * weighted[1][term] for term in vocabulary)
    norm_a = math.sqrt(sum(value * value for value in weighted[0].values()))
    norm_b = math.sqrt(sum(value * value for value in weighted[1].values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return min(1.0, max(0.0, dot / (norm_a * norm_b)))

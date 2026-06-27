"""A pure-Python linear query adapter trained with triplet loss.

The adapter is a ``dim x dim`` matrix ``W`` (initialised to the identity). At search
time the query embedding ``q`` is replaced by ``W q``. Training nudges ``W`` so that
``<W q, positive>`` grows and ``<W q, negative>`` shrinks. Because similarity here is a
dot product, the triplet-loss gradient is a clean outer product, so no autograd is
needed:  ``W[i][j] += lr * (positive[i] - negative[i]) * q[j]``  when the margin is
violated.
"""
from __future__ import annotations

import math
import random
from typing import List, Sequence, Tuple

Vector = List[float]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na, nb = math.sqrt(dot(a, a)), math.sqrt(dot(b, b))
    if na == 0 or nb == 0:
        return 0.0
    return dot(a, b) / (na * nb)


def _identity(dim: int) -> List[List[float]]:
    return [[1.0 if i == j else 0.0 for j in range(dim)] for i in range(dim)]


class LinearAdapter:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.W = _identity(dim)

    def transform(self, v: Vector) -> Vector:
        return [dot(row, v) for row in self.W]

    def fit(
        self,
        triplets: Sequence[Tuple[Vector, Vector, Vector]],
        epochs: int = 30,
        lr: float = 0.05,
        margin: float = 0.2,
    ) -> "LinearAdapter":
        for _ in range(epochs):
            for q, pos, neg in triplets:
                qa = self.transform(q)
                if margin - dot(qa, pos) + dot(qa, neg) > 0:  # margin violated
                    for i in range(self.dim):
                        delta = pos[i] - neg[i]
                        if delta == 0.0:
                            continue
                        row = self.W[i]
                        for j in range(self.dim):
                            row[j] += lr * delta * q[j]
        return self


def make_triplets(
    queries: Sequence[Vector], positives: Sequence[Vector], rng: random.Random
) -> List[Tuple[Vector, Vector, Vector]]:
    """Pair each query with its positive and one random (different) negative."""
    n = len(positives)
    triplets = []
    for i, (q, pos) in enumerate(zip(queries, positives)):
        j = i
        while j == i and n > 1:
            j = rng.randrange(n)
        triplets.append((q, pos, positives[j]))
    return triplets


def recall_at_k(adapter, queries, corpus, relevant, k: int = 5) -> float:
    hits = 0
    for q, gold in zip(queries, relevant):
        qa = adapter.transform(q) if adapter is not None else q
        top = sorted(range(len(corpus)), key=lambda i: -cosine(qa, corpus[i]))[:k]
        if gold in top:
            hits += 1
    return hits / len(queries) if queries else 0.0


def mrr(adapter, queries, corpus, relevant) -> float:
    total = 0.0
    for q, gold in zip(queries, relevant):
        qa = adapter.transform(q) if adapter is not None else q
        ranking = sorted(range(len(corpus)), key=lambda i: -cosine(qa, corpus[i]))
        total += 1.0 / (ranking.index(gold) + 1)
    return total / len(queries) if queries else 0.0

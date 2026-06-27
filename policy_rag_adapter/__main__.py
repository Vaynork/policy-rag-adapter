"""Demo: build a synthetic retrieval task and show recall@k before vs after adapting."""
from __future__ import annotations

import random

from .adapter import LinearAdapter, make_triplets, recall_at_k


def main(argv: list[str] | None = None) -> None:
    rng = random.Random(0)
    dim, n = 12, 40
    perm = list(range(dim))
    rng.shuffle(perm)
    docs = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n)]
    queries = []
    for d in docs:
        q = [0.0] * dim
        for m in range(dim):
            q[perm[m]] = d[m] + rng.gauss(0, 0.05)
        queries.append(q)
    relevant = list(range(n))

    before = recall_at_k(LinearAdapter(dim), queries, docs, relevant, k=3)
    adapter = LinearAdapter(dim).fit(make_triplets(queries, docs, rng), epochs=60, lr=0.1)
    after = recall_at_k(adapter, queries, docs, relevant, k=3)
    print(f"recall@3  before={before:.2f}  after={after:.2f}")


if __name__ == "__main__":
    main()

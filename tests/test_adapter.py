import random

from policy_rag_adapter import LinearAdapter, make_triplets, mrr, recall_at_k


def _synthetic(dim: int = 12, n: int = 40, seed: int = 1):
    """Queries are their gold doc with coordinates permuted + small noise, so an
    identity adapter retrieves poorly but a learned linear map recovers the doc."""
    rng = random.Random(seed)
    perm = list(range(dim))
    rng.shuffle(perm)
    docs = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n)]
    queries = []
    for d in docs:
        q = [0.0] * dim
        for m in range(dim):
            q[perm[m]] = d[m] + rng.gauss(0, 0.05)
        queries.append(q)
    return queries, docs, list(range(n)), rng


def test_adapter_improves_recall():
    queries, docs, relevant, rng = _synthetic(seed=1)
    dim = len(docs[0])
    before = recall_at_k(LinearAdapter(dim), queries, docs, relevant, k=3)
    adapter = LinearAdapter(dim).fit(make_triplets(queries, docs, rng), epochs=60, lr=0.1, margin=0.2)
    after = recall_at_k(adapter, queries, docs, relevant, k=3)
    assert after > before
    assert after >= 0.6


def test_adapter_improves_mrr():
    queries, docs, relevant, rng = _synthetic(seed=2)
    dim = len(docs[0])
    before = mrr(LinearAdapter(dim), queries, docs, relevant)
    adapter = LinearAdapter(dim).fit(make_triplets(queries, docs, rng), epochs=60, lr=0.1)
    after = mrr(adapter, queries, docs, relevant)
    assert after > before


def test_identity_transform():
    adapter = LinearAdapter(3)
    assert adapter.transform([1.0, 2.0, 3.0]) == [1.0, 2.0, 3.0]

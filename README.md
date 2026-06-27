# policy-rag-adapter

> Train a tiny **linear query-embedding adapter** (triplet loss) to improve **policy-document & claims** retrieval — no re-indexing, no embedding-model retraining.

[![CI](https://github.com/Vaynork/policy-rag-adapter/actions/workflows/ci.yml/badge.svg)](https://github.com/Vaynork/policy-rag-adapter/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

Open-source insurance-AI starter. Learns a small linear transform applied to *query* embeddings at search time, nudging them toward relevant policy/claims chunks and away from irrelevant ones. Your vector index stays exactly as it is — you only adapt the query side. Pure-Python, CPU-friendly, and fully reversible (it is one matrix, initialised at identity).

> ⚠️ Starter / research code. A toy-scale, pure-standard-library reference implementation — swap in NumPy/PyTorch and real embeddings for production scale.

## Install

```bash
git clone https://github.com/Vaynork/policy-rag-adapter
cd policy-rag-adapter
pip install -e ".[dev]"
```

No runtime dependencies — pure standard library.

## Quickstart

```python
from policy_rag_adapter import LinearAdapter, make_triplets, recall_at_k

# embeddings are plain lists of floats (your real ones come from an embedding model)
adapter = LinearAdapter(dim=16)
adapter.fit(triplets, epochs=40, lr=0.1, margin=0.2)   # (query, positive, negative)

adapted_query = adapter.transform(query_vec)            # apply before nearest-neighbour search
```

Run the demo (shows recall@k before vs after adapting):

```bash
python -m policy_rag_adapter
```

## Why a linear adapter

| Approach | Cost | Re-index corpus? | Reversible |
|---|---|---|---|
| Fine-tune the embedding model | High (GPU, data) | Yes | No |
| **Linear query adapter (this repo)** | **Low (CPU)** | **No** | **Yes** |
| Re-ranking model | Medium (latency) | No | Yes |

The adapter is a single matrix trained with **triplet loss**: it increases the similarity of a query to its relevant chunk and decreases it to an irrelevant one. At inference you apply it to the query embedding before your usual nearest-neighbour search.

## Metrics

`recall_at_k` and `mrr` over `(query, gold-doc)` pairs quantify retrieval gains before/after adapting.

## License

[Apache-2.0](LICENSE).

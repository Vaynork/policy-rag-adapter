"""Linear query-embedding adapter (triplet loss) for policy-document retrieval."""
from .adapter import LinearAdapter, cosine, make_triplets, mrr, recall_at_k

__all__ = ["LinearAdapter", "recall_at_k", "mrr", "make_triplets", "cosine"]
__version__ = "0.1.0"

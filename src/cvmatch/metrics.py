"""Ranking metrics: Precision@K and NDCG@K."""
import numpy as np


def precision_at_k(rels, k, threshold=2):
    """rels: relevance of items in ranked order. Relevant means >= threshold."""
    if k <= 0:
        return 0.0
    top = np.asarray(rels)[:k]
    return float((top >= threshold).sum() / k)


def dcg(rels, k):
    if k <= 0:
        return 0.0
    r = np.asarray(rels, dtype=float)[:k]
    return float(((2 ** r - 1) / np.log2(np.arange(2, r.size + 2))).sum())


def ndcg_at_k(rels, k):
    ideal = dcg(sorted(rels, reverse=True), k)
    return dcg(rels, k) / ideal if ideal > 0 else 0.0

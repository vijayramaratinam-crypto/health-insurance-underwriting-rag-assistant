"""Hybrid retrieval: dense (ChromaDB, MiniLM embeddings) + sparse (BM25), fused with
Reciprocal Rank Fusion (RRF), plus a metadata boost for same-diagnosis precedents."""
from functools import lru_cache

from rank_bm25 import BM25Okapi

from .kb import INDEX_DIR, all_chunks


@lru_cache(maxsize=1)
def _bm25():
    chunks = all_chunks()
    return BM25Okapi([c["text"].lower().split() for c in chunks]), chunks


@lru_cache(maxsize=1)
def _collection():
    import chromadb
    return chromadb.PersistentClient(path=str(INDEX_DIR)).get_collection("uw_kb")


def search(query: str, k: int = 6, doc_type: str = "claim", icd10: str | None = None,
           exclude_id: str | None = None, rrf_k: int = 60, mode: str = "hybrid") -> list[dict]:
    """Return top-k chunks of `doc_type` ('claim' or 'policy').
    mode: dense | bm25 | hybrid (RRF) ; the same-diagnosis boost applies when icd10 is given."""
    col = _collection()
    dense = col.query(query_texts=[query], n_results=40, where={"type": doc_type})["ids"][0]

    bm25, chunks = _bm25()
    scores = bm25.get_scores(query.lower().split())
    ranked = sorted(range(len(chunks)), key=lambda i: -scores[i])
    sparse = [chunks[i]["id"] for i in ranked if chunks[i]["meta"]["type"] == doc_type][:40]

    fused: dict[str, float] = {}
    lists = {"dense": (dense,), "bm25": (sparse,)}.get(mode, (dense, sparse))
    for lst in lists:
        for rank, cid in enumerate(lst):
            fused[cid] = fused.get(cid, 0) + 1 / (rrf_k + rank + 1)
    by_id = {c["id"]: c for c in chunks}
    if icd10:  # precedent boost: same diagnosis family
        for cid in fused:
            if by_id[cid]["meta"].get("icd10", "")[:3] == icd10[:3]:
                fused[cid] += 0.01
    fused.pop(exclude_id, None)
    best = sorted(fused, key=lambda x: -fused[x])[:k]
    return [{**by_id[i], "score": round(fused[i], 4)} for i in best]

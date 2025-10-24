# -------------------------------------------------------------
# Semantic Retrieval Evaluation — Dense vs BM25 vs Hybrid + Reranker


# Dataset: qa_eval_dataset.json  (organic QA pairs)
# -------------------------------------------------------------

import json
import statistics
from tqdm import tqdm
import numpy as np
from sklearn.metrics import ndcg_score
import weaviate
from sentence_transformers import SentenceTransformer, util
from weaviate.classes.query import Filter
from sentence_transformers import CrossEncoder



QA_PATH = "qa_eval_dataset.json"
COLLECTION_NAME = "EU_AI_Regulations"
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
RERANKER_MODEL = "BAAI/bge-reranker-base"
TOP_K = 10
SIM_THRESHOLD = 0.7        # cosine-sim threshold for "relevant" chunk
ADAPTIVE_RATIO = 0.8
MAX_FINAL = 10

def precision_at_k(relevant, retrieved, k):
    hits = sum(relevant[:k])
    return hits / k

def recall_at_k(relevant, retrieved, k):
    hits = sum(relevant[:k])
    return hits / max(sum(relevant), 1)

def mean_reciprocal_rank(relevant):
    for rank, rel in enumerate(relevant, 1):
        if rel:
            return 1 / rank
    return 0

def ndcg_at_k(relevant, k):
    rel = relevant[:k]
    if len(rel) < 2 or not any(rel):
        return 0
    rel_int = [1 if r else 0 for r in rel]
    return ndcg_score([rel_int], [rel_int])

print(" Connecting to Weaviate…")
client = weaviate.connect_to_local()
collection = client.collections.get(COLLECTION_NAME)

print(" Loading models…")
embed_model = SentenceTransformer(EMBED_MODEL)
reranker = CrossEncoder(RERANKER_MODEL)


def dense_retrieve(query, top_n=TOP_K):
    qv = embed_model.encode(query, normalize_embeddings=True)
    res = collection.query.near_vector(near_vector=qv.tolist(), limit=top_n)
    return [obj for obj in res.objects]

def sparse_retrieve(query, top_n=TOP_K):
    res = collection.query.bm25(query=query, limit=top_n)
    return [obj for obj in res.objects]

def reciprocal_rank_fusion(bm25_res, vec_res, k_rff=60):
    scores = {}
    for rank, obj in enumerate(bm25_res):
        scores[obj.uuid] = scores.get(obj.uuid, 0) + 1 / (k_rff + rank + 1)
    for rank, obj in enumerate(vec_res):
        scores[obj.uuid] = scores.get(obj.uuid, 0) + 1 / (k_rff + rank + 1)
    sorted_uuids = sorted(scores, key=scores.get, reverse=True)
    objs = []
    for uuid in sorted_uuids:
        o = collection.query.fetch_object_by_id(uuid)
        if o:
            o.properties["fused_score"] = scores[uuid]
            objs.append(o)
    return objs

def hybrid_retrieve(query, top_n=TOP_K):
    qv = embed_model.encode(query, normalize_embeddings=True)
    bm25_objs = sparse_retrieve(query, top_n)
    vec_objs  = dense_retrieve(query, top_n)
    fused = reciprocal_rank_fusion(bm25_objs, vec_objs)

    # ---- CrossEncoder reranking + adaptive filtering ----
    pairs = [(query, o.properties["text"]) for o in fused]
    scores = reranker.predict(pairs, convert_to_numpy=True)
    for o, s in zip(fused, scores):
        o.properties["rerank_score"] = float(s)
    fused_sorted = sorted(fused, key=lambda o: o.properties["rerank_score"], reverse=True)
    top = fused_sorted[0].properties["rerank_score"]
    filtered = [o for o in fused_sorted if o.properties["rerank_score"] >= top * ADAPTIVE_RATIO]
    final = filtered[:MAX_FINAL]
    return final

def semantic_eval(qas, retriever_fn, top_k=TOP_K):
    metrics = {"p@k": [], "r@k": [], "mrr": [], "ndcg": []}
    for qa in tqdm(qas, desc=f"Evaluating {retriever_fn.__name__}"):
        q, a = qa["query"], qa["answer"]
        answer_emb = embed_model.encode(a, normalize_embeddings=True)
        retrieved = retriever_fn(q, top_k)
        relevances = []
        for obj in retrieved:
            text = obj.properties["text"]
            chunk_emb = embed_model.encode(text, normalize_embeddings=True)
            sim = util.cos_sim(answer_emb, chunk_emb).item()
            relevances.append(sim >= SIM_THRESHOLD)

        metrics["p@k"].append(precision_at_k(relevances, retrieved, top_k))
        metrics["r@k"].append(recall_at_k(relevances, retrieved, top_k))
        metrics["mrr"].append(mean_reciprocal_rank(relevances))
        metrics["ndcg"].append(ndcg_at_k(relevances, top_k))
    return {m: statistics.mean(v) for m, v in metrics.items()}

if __name__ == "__main__":
    print("🔹 Loading QA dataset…")
    with open(QA_PATH, "r", encoding="utf-8") as f:
        qas = json.load(f)
    print(f" Loaded {len(qas)} QA pairs\n")

    dense_scores  = semantic_eval(qas, dense_retrieve)
    sparse_scores = semantic_eval(qas, sparse_retrieve)
    hybrid_scores = semantic_eval(qas, hybrid_retrieve)

    print("\n Retrieval Evaluation Summary (semantic relevance):")
    print("{:<10} {:>10} {:>10} {:>10} {:>10}".format("Method", "P@K", "R@K", "MRR", "nDCG"))
    for name, s in [
        ("Dense",  dense_scores),
        ("BM25",   sparse_scores),
        ("Hybrid", hybrid_scores),
    ]:
        print("{:<10} {:>10.3f} {:>10.3f} {:>10.3f} {:>10.3f}".format(
            name, s["p@k"], s["r@k"], s["mrr"], s["ndcg"]
        ))

    client.close()
    print("\n🔒Connection closed.")

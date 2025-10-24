# -------------------------------------------------------------
# Semantic Retrieval Evaluation — with Query Rewriting + Adaptive-K (Fixed)
# -------------------------------------------------------------
import json, statistics, re, time
from tqdm import tqdm
import numpy as np
from sklearn.metrics import ndcg_score
import weaviate
from sentence_transformers import SentenceTransformer, util, CrossEncoder
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

# ---------------- CONFIG ----------------
QA_PATH = "qa_eval_dataset.json"
COLLECTION_NAME = "EU_AI_Regulations"
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
RERANKER_MODEL = "BAAI/bge-reranker-base"
OLLAMA_MODEL = "llama3"


TOP_K = 10
SIM_THRESHOLD = 0.7
ADAPTIVE_RATIO = 0.8
MAX_FINAL = 10
USE_REWRITING = True  # toggle query rewriting on/off

# ---------------- METRIC FUNCTIONS ----------------
def precision_at_k(relevant, k): return sum(relevant[:k]) / k
def recall_at_k(relevant, k): return sum(relevant[:k]) / max(sum(relevant), 1)
def mean_reciprocal_rank(relevant):
    for rank, rel in enumerate(relevant, 1):
        if rel: return 1 / rank
    return 0
def ndcg_at_k(relevant, k):
    rel = relevant[:k]
    if len(rel) < 2 or not any(rel): return 0
    rel_int = [1 if r else 0 for r in rel]
    return ndcg_score([rel_int], [rel_int])

# ---------------- CONNECT ----------------
print("🔹 Connecting to Weaviate...")
client = weaviate.connect_to_local()
collection = client.collections.get(COLLECTION_NAME)

print("🔹 Loading models...")
embed_model = SentenceTransformer(EMBED_MODEL)
reranker = CrossEncoder(RERANKER_MODEL)
llm = OllamaLLM(model=OLLAMA_MODEL)

# ---------------- QUERY REWRITER ----------------
rewrite_prompt = ChatPromptTemplate.from_template("""
You are a query rewriter for a retrieval-augmented system.
Rewrite this query to be clearer, more detailed, and specific.
Then produce 3–5 focused sub-queries that cover different aspects.

Return ONLY valid JSON with no explanation:
{{
  "rewritten": "...",
  "sub_queries": ["...", "..."]
}}

Query: {user_query}
""")


rewrite_chain = rewrite_prompt | llm

def rewrite_and_expand_query_llm(user_query):
    """Call LLM, parse its JSON, and normalize subqueries."""
    raw = rewrite_chain.invoke({"user_query": user_query}).strip()
    # print("\n🧠 Raw rewrite output:", raw)  # Uncomment for debugging

    # Extract JSON substring robustly
    match = re.search(r"\{(?:[^{}]|(?:\{[^{}]*\}))*\}", raw, re.S)
    if match:
        snippet = match.group(0)
        try:
            data = json.loads(snippet)
        except Exception:
            # Try to isolate first valid JSON object
            snippet = snippet.split("}")[0] + "}"
            try:
                data = json.loads(snippet)
            except Exception:
                data = {"rewritten": user_query, "sub_queries": [user_query]}
    else:
        data = {"rewritten": user_query, "sub_queries": [user_query]}

    rewritten = data.get("rewritten", user_query)
    sub_queries = data.get("sub_queries", [rewritten])

    # ✅ Normalize sub_queries to always be a clean list[str]
    if isinstance(sub_queries, dict):
        sub_queries = list(sub_queries.values())
    elif isinstance(sub_queries, str):
        sub_queries = [sub_queries]
    elif isinstance(sub_queries, list):
        new_subqs = []
        for s in sub_queries:
            if isinstance(s, dict):
                new_subqs.extend([str(v) for v in s.values()])
            else:
                new_subqs.append(str(s))
        sub_queries = new_subqs
    else:
        sub_queries = [str(sub_queries)]

    # Always ensure rewritten query is included
    if rewritten not in sub_queries:
        sub_queries.append(rewritten)

    # Remove duplicates and empty strings
    sub_queries = [s.strip() for s in set(sub_queries) if s and isinstance(s, str)]

    return rewritten, sub_queries

# ---------------- RETRIEVAL HELPERS ----------------
def dense_retrieve(query, top_n=TOP_K):
    if USE_REWRITING:
        rewritten, subqs = rewrite_and_expand_query_llm(query)
        query = rewritten  # or merge subqs[0]
    qv = embed_model.encode([query], normalize_embeddings=True)[0]
    res = collection.query.near_vector(near_vector=qv.tolist(), limit=top_n)
    return [obj for obj in res.objects]

def sparse_retrieve(query, top_n=TOP_K):
    if USE_REWRITING:
        rewritten, subqs = rewrite_and_expand_query_llm(query)
        query = rewritten
    res = collection.query.bm25(query=query, limit=top_n)
    return [obj for obj in res.objects]

def reciprocal_rank_fusion(bm25_res, vec_res, k_rff=60):
    scores = {}
    for rank, o in enumerate(bm25_res):
        scores[o.uuid] = scores.get(o.uuid, 0) + 1/(k_rff+rank+1)
    for rank, o in enumerate(vec_res):
        scores[o.uuid] = scores.get(o.uuid, 0) + 1/(k_rff+rank+1)
    sorted_ids = sorted(scores, key=scores.get, reverse=True)
    objs = []
    for uid in sorted_ids:
        o = collection.query.fetch_object_by_id(uid)
        if o:
            o.properties["fused_score"] = scores[uid]
            objs.append(o)
    return objs

def hybrid_retrieve(query, top_n=TOP_K):
    if USE_REWRITING:
        _, subqs = rewrite_and_expand_query_llm(query)
    else:
        subqs = [query]

    all_candidates = {}
    for sq in subqs:
        if not isinstance(sq, str) or not sq.strip():
            continue
        qv = embed_model.encode([sq], normalize_embeddings=True)[0]
        bm25_objs = sparse_retrieve(sq, top_n)
        vec_objs = dense_retrieve(sq, top_n)
        fused = reciprocal_rank_fusion(bm25_objs, vec_objs)
        for o in fused:
            all_candidates[o.uuid] = max(all_candidates.get(o.uuid, 0), o.properties.get("fused_score", 1.0))

    candidates = []
    for uid, sc in all_candidates.items():
        obj = collection.query.fetch_object_by_id(uid)
        if obj:
            obj.properties["fused_score"] = sc
            candidates.append(obj)

    if not candidates:
        return []

    pairs = [(query, c.properties["text"]) for c in candidates]
    scores = reranker.predict(pairs, convert_to_numpy=True)
    for o, s in zip(candidates, scores):
        o.properties["rerank_score"] = float(s)
    ranked = sorted(candidates, key=lambda o: o.properties["rerank_score"], reverse=True)
    if not ranked:
        return []

    top = ranked[0].properties["rerank_score"]
    filtered = [o for o in ranked if o.properties["rerank_score"] >= top*ADAPTIVE_RATIO]
    final = filtered[:MAX_FINAL]
    return final or ranked[:top_n]

# ---------------- SEMANTIC EVAL ----------------
def semantic_eval(qas, retriever_fn, top_k=TOP_K):
    metrics = {"p@k": [], "r@k": [], "mrr": [], "ndcg": []}
    start = time.time()
    for qa in tqdm(qas, desc=f"Evaluating {retriever_fn.__name__}"):
        q, a = qa["query"], qa["answer"]
        answer_emb = embed_model.encode([a], normalize_embeddings=True)[0]
        retrieved = retriever_fn(q, top_k)
        relevances = []
        for obj in retrieved:
            text = obj.properties["text"]
            chunk_emb = embed_model.encode([text], normalize_embeddings=True)[0]
            sim = util.cos_sim(answer_emb, chunk_emb).item()
            relevances.append(sim >= SIM_THRESHOLD)
        metrics["p@k"].append(precision_at_k(relevances, top_k))
        metrics["r@k"].append(recall_at_k(relevances, top_k))
        metrics["mrr"].append(mean_reciprocal_rank(relevances))
        metrics["ndcg"].append(ndcg_at_k(relevances, top_k))
    duration = time.time() - start
    avg_time = duration / len(qas)
    scores = {m: statistics.mean(v) for m, v in metrics.items()}
    scores["avg_time"] = avg_time
    return scores

# ---------------- MAIN ----------------
if __name__ == "__main__":
    with open(QA_PATH,"r",encoding="utf-8") as f: qas = json.load(f)
    print(f"✅ Loaded {len(qas)} QA pairs\n")

    dense_scores  = semantic_eval(qas, dense_retrieve)
    sparse_scores = semantic_eval(qas, sparse_retrieve)
    hybrid_scores = semantic_eval(qas, hybrid_retrieve)

    print("\n📊 Retrieval Evaluation Summary (semantic relevance):")
    print("{:<10} {:>10} {:>10} {:>10} {:>10} {:>12}".format("Method","P@K","R@K","MRR","nDCG","AvgTime(s)"))
    for name,s in [("Dense",dense_scores),("BM25",sparse_scores),("Hybrid",hybrid_scores)]:
        print("{:<10} {:>10.3f} {:>10.3f} {:>10.3f} {:>10.3f} {:>12.2f}".format(
            name, s["p@k"], s["r@k"], s["mrr"], s["ndcg"], s["avg_time"]
        ))

    try:
        if client and client.is_connected():
            client.close()
    except Exception:
        pass

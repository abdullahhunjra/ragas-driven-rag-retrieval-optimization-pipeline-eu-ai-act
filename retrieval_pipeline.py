import weaviate
from sentence_transformers import SentenceTransformer, CrossEncoder
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
import json, re
from typing import List


COLLECTION_NAME = "EU_AI_Regulations"
EMBED_MODEL = "BAAI/bge-base-en-v1.5"      
RERANKER_MODEL = "BAAI/bge-reranker-base"  
OLLAMA_MODEL = "llama3"                    


llm = OllamaLLM(model=OLLAMA_MODEL)
embed_model = SentenceTransformer(EMBED_MODEL)
reranker = CrossEncoder(RERANKER_MODEL)


client = weaviate.connect_to_local()
collection = client.collections.get(COLLECTION_NAME)
print(f" Connected to Weaviate collection: {COLLECTION_NAME}")


rewrite_prompt = ChatPromptTemplate.from_template("""
You are a query rewriter for a retrieval-augmented generation system.
Rewrite this query to be clearer, more detailed, and specific.
Return valid JSON:
{{
    "rewritten": "..."
}}
Query: {user_query}
""")
rewrite_chain = rewrite_prompt | llm

def rewrite_query(user_query: str) -> str:
    """Rewrite query to improve clarity (optional)."""
    raw = rewrite_chain.invoke({"user_query": user_query}).strip()
    try:
        match = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(match.group(0)) if match else {"rewritten": user_query}
        return data.get("rewritten", user_query)
    except Exception:
        return user_query


def dense_retrieve(query: str, top_k: int = 10):
    """Retrieve top-k relevant chunks using dense embeddings."""
    qv = embed_model.encode(query, normalize_embeddings=True)
    results = collection.query.near_vector(near_vector=qv.tolist(), limit=top_k)
    print(f"\n📚 Retrieved {len(results.objects)} chunks using dense retrieval")
    return results.objects


def rerank_results(query: str, candidates, score_ratio=0.8, max_final=10):
    """Re-rank candidate chunks using a CrossEncoder reranker."""
    if not candidates:
        print(" No candidates to rerank.")
        return []
    
    pairs = [(query, c.properties["text"]) for c in candidates]
    rerank_scores = reranker.predict(pairs, convert_to_numpy=True)

    for obj, s in zip(candidates, rerank_scores):
        obj.properties["rerank_score"] = float(s)

    sorted_objs = sorted(candidates, key=lambda o: o.properties["rerank_score"], reverse=True)
    top_score = sorted_objs[0].properties["rerank_score"]
    filtered = [o for o in sorted_objs if o.properties["rerank_score"] >= top_score * score_ratio]
    final = filtered[:max_final]

    print(f"🏆 Reranked: kept {len(final)} chunks from {len(candidates)} candidates")
    return final


def dense_retrieval_pipeline(user_query: str, top_k: int = 10, use_reranker: bool = True):
    """Full dense retrieval pipeline (query → retrieval → rerank)."""
    print("\n===============================")
    print(f"USER QUERY: {user_query}")
    print("===============================")

    rewritten = user_query  # rewrite_query(user_query)
    print(f"🧠 Using query: {rewritten}")

    candidates = dense_retrieve(rewritten, top_k=top_k)
    final = rerank_results(rewritten, candidates) if use_reranker else candidates

    print(f"\n Dense retrieval pipeline complete ({len(final)} chunks ready).")
    return final


def close_connection():
    """Close Weaviate client cleanly."""
    try:
        if client and client.is_connected():
            client.close()
            print("🔒 Connection closed.")
    except Exception as e:
        print(" Error closing connection:", e)

import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import PromptTemplate


INPUT_JSON = Path("data/EU_Regulations_enriched.json") 
OUTPUT_JSON = Path("data/EU_Regulations_chunks_hybrid.json")
OLLAMA_MODEL = "llama3" 
SIMILARITY_THRESHOLD = 0.82 


def detect_semantic_boundaries(text_blocks, embeddings, threshold=0.82):
    """Detect boundaries where adjacent similarity drops below threshold."""
    sims = cosine_similarity(embeddings[:-1], embeddings[1:]).diagonal()
    boundaries = [i + 1 for i, sim in enumerate(sims) if sim < threshold]
    return boundaries

def group_by_boundaries(text_blocks, boundaries):
    """Group consecutive blocks into semantic chunks."""
    chunks, start = [], 0
    for b in boundaries + [len(text_blocks)]:
        chunks.append(" ".join(text_blocks[start:b]))
        start = b
    return chunks


def refine_chunks_with_llm(chunks, llm):
    """Ask the LLM to verify logical completeness and merge/split if needed."""
    prompt = PromptTemplate.from_template("""
You are a legal document structuring assistant.
Review the following chunks from a regulation.
Ensure each chunk is self-contained, logically complete, and not cut mid-idea.
If necessary, merge or split chunks to improve coherence.
Return ONLY a JSON list of improved chunk texts (strings only).

Chunks:
{chunks}
""")

    response = llm.invoke(prompt.format(chunks=json.dumps(chunks, ensure_ascii=False)))
    try:
        refined = json.loads(response.content)
        if isinstance(refined, list):
            return refined
    except Exception:
        pass
    return chunks 


def hybrid_chunking():
    print(" Loading enriched JSON…")
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Keep meaningful text
    text_blocks = [item["text"].strip() for item in data if len(item["text"].strip()) > 30]
    print(f" Loaded {len(text_blocks)} text blocks")

    print("🧠 Generating sentence embeddings…")
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embed_model.encode(text_blocks, normalize_embeddings=True)

    print("🔍 Detecting semantic boundaries…")
    boundaries = detect_semantic_boundaries(text_blocks, embeddings, SIMILARITY_THRESHOLD)
    semantic_chunks = group_by_boundaries(text_blocks, boundaries)
    print(f"🧩 Initial semantic chunks: {len(semantic_chunks)}")

    print("🤖 Refining chunks with LLM (Ollama)…")
    llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.2)
    final_chunks = refine_chunks_with_llm(semantic_chunks, llm)
    print(f"✅ Final refined chunks: {len(final_chunks)}")

    # ------------- METADATA PROPAGATION -------------
    # Each chunk inherits metadata from the nearest source block
    final_json = []
    for i, chunk in enumerate(final_chunks):
        
        source_idx = min(i, len(data) - 1)
        meta = data[source_idx]
        final_json.append({
            "id": i,
            "text": chunk,
            "metadata": {
                "heading": meta.get("heading", "Unknown"),
                "category": meta.get("category", "Unknown"),
                "page_number": meta.get("page_number", None),
                "source": meta.get("filename", "EU_Regulations.pdf"),
            },
        })

  
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(final_json, f, indent=2, ensure_ascii=False)

    print(f" Saved refined, metadata-enriched chunks → {OUTPUT_JSON}")

if __name__ == "__main__":
    hybrid_chunking()

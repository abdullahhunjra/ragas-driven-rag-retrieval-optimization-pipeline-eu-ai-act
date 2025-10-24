import json, os, time
from tqdm import tqdm
from langchain_ollama import OllamaLLM
from retrieval_pipeline import dense_retrieval_pipeline, close_connection 



QA_PATH = "qa_eval_dataset.json"         
OUTPUT_PATH = "ragas_dataset_production.json"
OLLAMA_MODEL = "llama3"
BATCH_SAVE = 10 


llm = OllamaLLM(model=OLLAMA_MODEL)
print(" LLM initialized (Llama3)")



def build_ragas_dataset():
   
    with open(QA_PATH, "r", encoding="utf-8") as f:
        qa_pairs = json.load(f)
    print(f" Loaded {len(qa_pairs)} QA pairs")

    
    ragas_ready = []
    if os.path.exists(OUTPUT_PATH):
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            ragas_ready = json.load(f)
        done = {r["question"] for r in ragas_ready}
        print(f" Resuming from {len(done)} already processed\n")
    else:
        done = set()

   
    for i, qa in enumerate(tqdm(qa_pairs, desc="Building RAGAS dataset")):
        question = qa["query"]
        ground_truth = qa["answer"]

        if question in done:
            continue

        
        chunks = dense_retrieval_pipeline(question)
        contexts = [c.properties["text"] for c in chunks]

       
        context_text = "\n\n".join(contexts)
        prompt = f"""
You are an AI assistant specializing in the EU AI Act.
Answer only using the context below. Be concise, factual, and faithful.

Context:
{context_text}

Question:
{question}

Answer:
"""
        try:
            model_answer = llm.invoke(prompt).strip()
        except Exception as e:
            print(f"Generation failed for question {i}: {e}")
            model_answer = ""

        
        ragas_ready.append({
            "question": question,
            "contexts": contexts,
            "answer": model_answer,
            "ground_truth": ground_truth
        })

        
        if (i + 1) % BATCH_SAVE == 0:
            with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
                json.dump(ragas_ready, f, indent=2, ensure_ascii=False)
            print(f"Progress saved ({len(ragas_ready)} / {len(qa_pairs)})")

    # Final save
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(ragas_ready, f, indent=2, ensure_ascii=False)
    print(f"\n RAGAS dataset built → {OUTPUT_PATH}")
    print(f" Total records: {len(ragas_ready)}")

if __name__ == "__main__":
    try:
        build_ragas_dataset()
    finally:
        close_connection()
        print("Weaviate connection closed.")

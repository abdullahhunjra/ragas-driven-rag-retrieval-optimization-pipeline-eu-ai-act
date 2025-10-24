import os
import json
import time
from tqdm import tqdm
from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv() 

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError(
        " OPENAI_API_KEY not found"
    )
os.environ["OPENAI_API_KEY"] = api_key


RAGAS_DATA_PATH = "ragas_dataset_production.json" 
RESULTS_PATH = "ragas_results.json"
SUMMARY_PATH = "ragas_final_summary.json"
OPENAI_MODEL = "gpt-3.5-turbo" 


with open(RAGAS_DATA_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"✅ Loaded {len(data)} records for RAGAS evaluation")


dataset = Dataset.from_list([
    {
        "question": r["question"],
        "contexts": r["contexts"],
        "answer": r["answer"],
        "ground_truth": r["ground_truth"],
    }
    for r in data if r.get("answer")
])


llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0)
embeddings = OpenAIEmbeddings()
print(f"Using OpenAI model: {OPENAI_MODEL}\n")


def safe_evaluate(dataset):
    """Run RAGAS evaluation in safe batches with checkpointing."""
    total = len(dataset)
    batch_size = 25
    results_all = []

   
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, "r", encoding="utf-8") as f:
            results_all = json.load(f)
        done = len(results_all)
        print(f"🔁 Resuming from batch {done * batch_size}/{total}\n")
    else:
        done = 0

    for start in tqdm(range(done * batch_size, total, batch_size), desc="Evaluating", ncols=100):
        end = min(start + batch_size, total)
        subset = dataset.select(range(start, end))
        try:
            result = evaluate(
                dataset=subset,
                metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
                llm=llm,
                embeddings=embeddings,
            )

            scores = {
                "range": [start, end],
                "faithfulness": result["faithfulness"],
                "answer_relevancy": result["answer_relevancy"],
                "context_precision": result["context_precision"],
                "context_recall": result["context_recall"],
            }

            results_all.append(scores)
            print(f"Batch {start}-{end}: {scores}")

          
            with open(RESULTS_PATH, "w", encoding="utf-8") as f:
                json.dump(results_all, f, indent=2)

            time.sleep(2)  

        except Exception as e:
            print(f" Error on batch {start}-{end}: {e}")
            time.sleep(5)
            continue

    print("\n🎯 Evaluation complete for all batches!")
    return results_all


if __name__ == "__main__":
    results_all = safe_evaluate(dataset)

   
    avg_scores = {
        "faithfulness": sum(r["faithfulness"] for r in results_all) / len(results_all),
        "answer_relevancy": sum(r["answer_relevancy"] for r in results_all) / len(results_all),
        "context_precision": sum(r["context_precision"] for r in results_all) / len(results_all),
        "context_recall": sum(r["context_recall"] for r in results_all) / len(results_all),
    }

    print("\nFinal RAGAS Evaluation (averaged):")
    for k, v in avg_scores.items():
        print(f"{k:<20}: {v:.3f}")

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(avg_scores, f, indent=2)

    print(f"\n Final summary saved → {SUMMARY_PATH}")

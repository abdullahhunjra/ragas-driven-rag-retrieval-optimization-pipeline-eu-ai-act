import json
import math
import numpy as np

INPUT_PATH = "ragas_results.json"         
SUMMARY_PATH = "ragas_summary.json"       


with open(INPUT_PATH, "r", encoding="utf-8") as f:
    results_all = json.load(f)

print(f" Loaded {len(results_all)} result batches")


all_faith, all_relev, all_prec, all_recall = [], [], [], []

for r in results_all:
    all_faith.extend([float(x) for x in r.get("faithfulness", []) if not (x is None or math.isnan(float(x)))])
    all_relev.extend([float(x) for x in r.get("answer_relevancy", []) if not (x is None or math.isnan(float(x)))])
    all_prec.extend([float(x) for x in r.get("context_precision", []) if not (x is None or math.isnan(float(x)))])
    all_recall.extend([float(x) for x in r.get("context_recall", []) if not (x is None or math.isnan(float(x)))])

def safe_avg(values):
    return float(np.mean(values)) if values else 0.0


avg_scores = {
    "faithfulness": safe_avg(all_faith),
    "answer_relevancy": safe_avg(all_relev),
    "context_precision": safe_avg(all_prec),
    "context_recall": safe_avg(all_recall),
}

print("\n📊 Final RAGAS Evaluation Summary:")
for k, v in avg_scores.items():
    print(f"{k:<20}: {v:.3f}")


with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
    json.dump(avg_scores, f, indent=2)

print(f"\nSummary saved → {SUMMARY_PATH}")

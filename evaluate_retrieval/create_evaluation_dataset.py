import fitz
import json, re
from tqdm import tqdm
from langchain_ollama import OllamaLLM

PDF_PATH = "data/EU_Regulations.pdf"
OLLAMA_MODEL = "llama3"
OUTPUT_PATH = "qa_eval_dataset.json"

WINDOW_SIZE = 2000   
STEP_SIZE   = 1700     
QA_PER_SECTION = 5    

llm = OllamaLLM(model=OLLAMA_MODEL)
print(" Ollama model loaded")

print(f"\n📖 Extracting text from {PDF_PATH}...")
doc = fitz.open(PDF_PATH)
full_text = "\n".join(page.get_text("text") for page in doc)
words = full_text.split()
print(f" Extracted {len(words)} words from {len(doc)} pages")

prompt_template = """
You are building a QA dataset for a retrieval system.

Based on the following legal text, write {num} realistic question–answer pairs.
Each question should reflect something a policymaker, lawyer, or researcher might ask.
Each answer should quote or paraphrase the text directly.
Return only valid JSON like:
[
  {{"query": "...", "answer": "..."}},
  ...
]

Text:
{section}
"""

qa_dataset = []
print("\n Generating Q&A pairs with rolling window...\n")

for start in tqdm(range(0, len(words), STEP_SIZE), desc="Processing windows"):
    section = " ".join(words[start:start+WINDOW_SIZE])
    if len(section.split()) < 1000:
        break 

    prompt = prompt_template.format(num=QA_PER_SECTION, section=section)
    raw = llm.invoke(prompt)

    
    match = re.search(r"\[.*\]", raw, re.S)
    try:
        qas = json.loads(match.group(0)) if match else []
    except Exception:
        qas = []

    if qas:
        qa_dataset.extend(qas)

print(f" Generated {len(qa_dataset)} Q&A pairs total")


with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(qa_dataset, f, indent=2, ensure_ascii=False)

print(f"\n Saved dataset → {OUTPUT_PATH}")
print("🎯 Rolling window generation complete — ready for retrieval evaluation.")

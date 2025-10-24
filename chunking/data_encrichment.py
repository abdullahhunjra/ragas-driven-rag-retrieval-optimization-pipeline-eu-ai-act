import json
from pathlib import Path

INPUT_JSON = Path("data/EU_Regulations_structured.json")
OUTPUT_JSON = Path("data/EU_Regulations_enriched.json")

def propagate_headings(elements):
    current_heading = "Document Start"
    enriched = []

    for el in elements:
        text = el.get("text", "").strip()
        cat = el.get("category", "").strip()

        if not text:
            continue

        if cat in ["Title", "Subtitle"]:
            current_heading = text
            continue

        if cat in ["NarrativeText", "ListItem"]:
            enriched.append({
                "text": text,
                "heading": current_heading,
                "category": cat,
                "page_number": el.get("page_number"),
                "filename": el.get("filename")
            })
    return enriched

def enrich_document():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    enriched = propagate_headings(data)
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(enriched, f, indent=2, ensure_ascii=False)

    print(f" Saved enriched document → {OUTPUT_JSON}")

if __name__ == "__main__":
    enrich_document()

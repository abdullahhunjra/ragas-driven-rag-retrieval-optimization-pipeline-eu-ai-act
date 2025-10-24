from unstructured.partition.pdf import partition_pdf
from pathlib import Path
import json
import re

def clean_text_block(text: str) -> str:
    """Cleans a single text block: removes URLs, ELI links, and boilerplate lines."""
    text = text.strip()

    # --- Remove ELI footer lines and URLs
    text = re.sub(r"ELI:\s*\S+", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"http\S+", " ", text, flags=re.IGNORECASE)

    # --- Remove EU journal references, page numbers, boilerplate --------
    text = re.sub(r"(Official Journal|EUR-Lex|Page\s*\d+|L\s*\d+/\d+)", " ", text, flags=re.IGNORECASE)

    # --- Remove extra whitespace -----
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_eu_ai_act_pdf(pdf_path, output_json="data/EU_Regulations_cleaned.json"):
    """
    Cleans and structures the EU AI Act PDF using Unstructured.io.
    Removes headers/footers, redundant ELI links, and preserves hierarchy (titles, paragraphs, lists, etc.)
    Outputs structured JSON suitable for semantic or LLM-based chunking.
    """

    pdf_path = Path(pdf_path)
    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    print(f" Processing file: {pdf_path.name}")

    # Partition PDF into structured elements ---
    elements = partition_pdf(
        filename=str(pdf_path),
        strategy="hi_res",          
        include_page_breaks=True,   
        infer_table_structure=True 
    )

    structured_data = []
    for i, el in enumerate(elements):
        
        if el.category in ["Header", "Footer"]:
            continue

        text = el.text.strip()
        if not text:
            continue

       
        text = clean_text_block(text)
        if not text:
            continue

        meta = el.metadata.to_dict() if el.metadata else {}
        structured_data.append({
            "id": i,
            "category": el.category,  # e.g. Title, NarrativeText, ListItem, Table
            "text": text,
            "page_number": meta.get("page_number", None),
            "filename": pdf_path.name,
        })

    print(f" Extracted and cleaned {len(structured_data)} structured elements")

    
    clean_data = []
    for item in structured_data:
        if len(item["text"]) < 25 and item["category"] not in ["Title", "ListItem"]:
            continue
        clean_data.append(item)

    print(f"✅ Retained {len(clean_data)} meaningful data elements")

    
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(clean_data, f, indent=2, ensure_ascii=False)

    print(f" Cleaned structured data saved to: {output_json}")

    return clean_data


if __name__ == "__main__":
    pdf_path = "data/EU_Regulations.pdf"
    output_json = "data/EU_Regulations_structured.json"
    clean_eu_ai_act_pdf(pdf_path, output_json)

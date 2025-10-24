import weaviate
from weaviate.classes.config import Property, DataType, Configure
import json
from tqdm import tqdm
from sentence_transformers import SentenceTransformer


DATA_PATH = "data/EU_Regulations_chunks_hybrid.json"
COLLECTION_NAME = "EU_AI_Regulations"
EMBED_MODEL = "BAAI/bge-base-en-v1.5"


client = weaviate.connect_to_local(
    host="localhost",
    port=8080,
    grpc_port=50051,
)
print(" Connected to Weaviate")

# ---------------- CREATE COLLECTION IF NOT EXISTS ----------------
existing_collections = client.collections.list_all() 
if COLLECTION_NAME not in existing_collections:
    client.collections.create(
        name=COLLECTION_NAME,
        vector_config=Configure.Vectorizer.none(), 
        properties=[
            Property(name="text", data_type=DataType.TEXT),
            Property(name="heading", data_type=DataType.TEXT),
            Property(name="category", data_type=DataType.TEXT),
            Property(name="page_number", data_type=DataType.INT),
        ],
    )
    print(f" Created collection '{COLLECTION_NAME}'")

collection = client.collections.get(COLLECTION_NAME)


with open(DATA_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

texts = [item["text"] for item in data]
model = SentenceTransformer(EMBED_MODEL)
embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)


with collection.batch.dynamic() as batch:
    for chunk, emb in tqdm(zip(data, embeddings), total=len(data), desc="Uploading to Weaviate"):
        meta = chunk.get("metadata", {})
        batch.add_object(
            properties={
                "text": chunk["text"],
                "heading": meta.get("heading", "Unknown"),
                "category": meta.get("category", "Unknown"),
                "page_number": meta.get("page_number", 0),
            },
            vector=emb.tolist(),
        )

print(f" Inserted {len(data)} chunks into collection '{COLLECTION_NAME}'")

client.close()
print(" Connection closed successfully.")

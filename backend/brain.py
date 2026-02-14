import chromadb
from sentence_transformers import SentenceTransformer
import re
import numpy as np

# Initialize the AI Model (Local)
model = SentenceTransformer('all-MiniLM-L6-v2')

# Initialize ChromaDB Persistent Client
client = chromadb.PersistentClient(path="./chroma_data")
collection = client.get_or_create_collection(name="notes", metadata={"hnsw:space": "cosine"})

CATEGORIES = ["Work", "Personal", "Finance", "Education", "Project Deadlines", "Research"]

def store_chunks(chunks_with_metadata, filename):
    """Stores text chunks and their associated page numbers in the vector DB."""
    if not chunks_with_metadata: return
        
    texts = [c["text"] for c in chunks_with_metadata]
    # Critical: Store 'page' in metadata
    metadatas = [{"source": filename, "page": int(c.get("page", 1))} for c in chunks_with_metadata]
    batch_ids = [f"{filename}_{j}_{np.random.randint(0,100000)}" for j in range(len(texts))]

    for i in range(0, len(texts), 100):
        collection.add(
            ids=batch_ids[i:i+100], 
            embeddings=model.encode(texts[i:i+100]).tolist(), 
            documents=texts[i:i+100], 
            metadatas=metadatas[i:i+100]
        )

def get_auto_category(text):
    """Uses Cosine Similarity to find the best category for a note."""
    if not text: return "General"
    note_vec = model.encode([text])
    cat_vecs = model.encode(CATEGORIES)
    similarities = np.dot(note_vec, cat_vecs.T) / (np.linalg.norm(note_vec) * np.linalg.norm(cat_vecs, axis=1))
    best_index = np.argmax(similarities)
    if similarities[0][best_index] < 0.25:
        return "General"
    return CATEGORIES[best_index]

def search_notes(query_text, n_results=10):
    """Semantic Search returning snippets AND page numbers."""
    if not query_text: return []

    pattern = re.compile(rf'({re.escape(query_text)})', re.IGNORECASE)
    docs_map = {}

    query_vector = model.encode([query_text]).tolist()
    raw = collection.query(query_embeddings=query_vector, n_results=15)

    if raw and raw['ids'] and len(raw['ids'][0]) > 0:
        for i in range(len(raw['ids'][0])):
            meta = raw['metadatas'][0][i]
            fname = meta['source']
            page = meta.get('page', 1)
            text = raw['documents'][0][i]
            distance = raw['distances'][0][i]
            similarity = 1 - distance
            
            # Key by File + Page to group chunks found on the same page
            result_key = f"{fname}_p{page}"

            if result_key not in docs_map:
                is_title_match = pattern.search(fname)
                docs_map[result_key] = {
                    "file_name": fname, 
                    "page": page,
                    "display_name": pattern.sub(r'<mark>\1</mark>', fname) if is_title_match else fname,
                    "paragraphs": [], 
                    "score": similarity
                }

            # Highlight the text snippet
            snippet = text[:200] + "..." if len(text) > 200 else text
            highlighted = pattern.sub(r'<mark>\1</mark>', snippet)
            
            if highlighted not in docs_map[result_key]["paragraphs"]:
                docs_map[result_key]["paragraphs"].append(highlighted)

    sorted_results = sorted(docs_map.values(), key=lambda x: x["score"], reverse=True)
    return sorted_results[:n_results]

def delete_from_brain(filename):
    """Cleans up vectors for a deleted file."""
    try:
        collection.delete(where={"source": filename})
    except Exception as e:
        print(f"Error: {e}")

        
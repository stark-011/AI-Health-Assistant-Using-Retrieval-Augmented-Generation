# build_index.py (Updated for Local Embeddings)

import os, pickle, numpy as np, faiss
from sentence_transformers import SentenceTransformer  # <-- Import this
from utils.chunking import chunk_text
from utils.pdf_reader import read_pdf_text

# 1. Load the local model from Hugging Face.
# The first time you run this, it will be downloaded automatically.
EMBED_MODEL = SentenceTransformer('all-MiniLM-L6-v2')

def get_embeddings(texts):
    # 2. The model's .encode() method handles everything.
    vectors = EMBED_MODEL.encode(texts, show_progress_bar=True)
    # 3. Ensure vectors are normalized (good practice for FAISS with IP)
    faiss.normalize_L2(vectors)
    return vectors.astype(np.float32)

if __name__ == "__main__":
    pdf_path = "rag/health_doc.pdf"
    text = read_pdf_text(pdf_path)
    chunks = chunk_text(text, 400, 80)
    print(f"✅ Total chunks created: {len(chunks)}")

    vects = get_embeddings(chunks)
    dim = vects.shape[1]
    # Using IndexFlatIP requires normalized vectors
    index = faiss.IndexIDMap(faiss.IndexFlatIP(dim))
    ids = np.arange(len(chunks)).astype(np.int64)
    index.add_with_ids(vects, ids)

    os.makedirs("rag", exist_ok=True)
    faiss.write_index(index, "rag/faiss.index")
    with open("rag/chunks.pkl", "wb") as f:
        pickle.dump({"chunks": chunks}, f)

    print("✅ Local embeddings saved to rag/faiss.index")